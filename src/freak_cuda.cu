#include <vector>

#include <cuda_runtime.h>

#include <opencv2/core/core.hpp>

namespace cv {
namespace {

static const int CV_FREAK_NB_SCALES = 64;
static const int CV_FREAK_NB_ORIENTATION = 256;
static const int CV_FREAK_NB_POINTS = 43;
static const int CV_FREAK_NB_ORIENPAIRS = 45;

struct PatternPoint
{
    float x;
    float y;
    float sigma;
};

struct OrientationPair
{
    unsigned char i;
    unsigned char j;
    int weight_dx;
    int weight_dy;
};

__device__ unsigned char meanIntensityDevice( const unsigned char* image,
                                              const int imageCols,
                                              const size_t imageStep,
                                              const int* integral,
                                              const size_t integralStep,
                                              const float kp_x,
                                              const float kp_y,
                                              const int scale,
                                              const int rot,
                                              const int point,
                                              const PatternPoint* patternLookup )
{
    const PatternPoint& freakPoint =
        patternLookup[scale*CV_FREAK_NB_ORIENTATION*CV_FREAK_NB_POINTS + rot*CV_FREAK_NB_POINTS + point];
    const float xf = freakPoint.x + kp_x;
    const float yf = freakPoint.y + kp_y;
    const int x = int(xf);
    const int y = int(yf);
    const float radius = freakPoint.sigma;

    int ret_val;
    if( radius < 0.5f ) {
        const int r_x = int((xf - x) * 1024.0f);
        const int r_y = int((yf - y) * 1024.0f);
        const int r_x_1 = (1024 - r_x);
        const int r_y_1 = (1024 - r_y);
        const unsigned char* ptr = image + (size_t)y * imageStep + x;

        ret_val = (r_x_1 * r_y_1 * int(*ptr));
        ptr++;
        ret_val += (r_x * r_y_1 * int(*ptr));
        ptr += imageStep;
        ret_val += (r_x * r_y * int(*ptr));
        ptr--;
        ret_val += (r_x_1 * r_y * int(*ptr));
        return (unsigned char)((ret_val + 512) / 1024);
    }

    const int x_left = int(xf - radius + 0.5f);
    const int y_top = int(yf - radius + 0.5f);
    const int x_right = int(xf + radius + 1.5f);
    const int y_bottom = int(yf + radius + 1.5f);

    const int* row_bottom = (const int*)((const unsigned char*)integral + (size_t)y_bottom * integralStep);
    const int* row_top = (const int*)((const unsigned char*)integral + (size_t)y_top * integralStep);

    ret_val = row_bottom[x_right];
    ret_val -= row_bottom[x_left];
    ret_val += row_top[x_left];
    ret_val -= row_top[x_right];
    ret_val = ret_val / ((x_right - x_left) * (y_bottom - y_top));

    (void)imageCols;
    return (unsigned char)ret_val;
}

__global__ void freakPointsKernel( const unsigned char* image,
                                   const int imageRows,
                                   const int imageCols,
                                   const size_t imageStep,
                                   const int* integral,
                                   const int integralRows,
                                   const int integralCols,
                                   const size_t integralStep,
                                   const float* kpX,
                                   const float* kpY,
                                   const int* kpScaleIdx,
                                   const int keypointCount,
                                   const bool orientationNormalized,
                                   const PatternPoint* patternLookup,
                                   const OrientationPair* orientationPairs,
                                   unsigned char* outPoints,
                                   float* outAngles )
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if( idx >= keypointCount )
        return;

    const float kp_x = kpX[idx];
    const float kp_y = kpY[idx];
    const int scale = kpScaleIdx[idx];
    unsigned char pointsValue[CV_FREAK_NB_POINTS];
    int thetaIdx = 0;
    float angle = 0.0f;

    if( orientationNormalized ) {
        for( int i = 0; i < CV_FREAK_NB_POINTS; ++i ) {
            pointsValue[i] = meanIntensityDevice(image, imageCols, imageStep,
                                                 integral, integralStep,
                                                 kp_x, kp_y, scale, 0, i, patternLookup);
        }

        int direction0 = 0;
        int direction1 = 0;
        for( int m = 0; m < CV_FREAK_NB_ORIENPAIRS; ++m ) {
            const int delta = int(pointsValue[orientationPairs[m].i]) - int(pointsValue[orientationPairs[m].j]);
            direction0 += delta * orientationPairs[m].weight_dx / 2048;
            direction1 += delta * orientationPairs[m].weight_dy / 2048;
        }
        angle = atan2f((float)direction1, (float)direction0) * (180.0f / 3.14159265358979323846f);
        thetaIdx = int(float(CV_FREAK_NB_ORIENTATION) * angle * (1.0f / 360.0f) + 0.5f);
        if( thetaIdx < 0 )
            thetaIdx += CV_FREAK_NB_ORIENTATION;
        if( thetaIdx >= CV_FREAK_NB_ORIENTATION )
            thetaIdx -= CV_FREAK_NB_ORIENTATION;
    }

    unsigned char* dst = outPoints + idx * CV_FREAK_NB_POINTS;
    for( int i = 0; i < CV_FREAK_NB_POINTS; ++i ) {
        dst[i] = meanIntensityDevice(image, imageCols, imageStep,
                                     integral, integralStep,
                                     kp_x, kp_y, scale, thetaIdx, i, patternLookup);
    }

    outAngles[idx] = angle;

    (void)imageRows;
    (void)integralRows;
    (void)integralCols;
}

} // namespace

bool freakComputePointsCuda( const cv::Mat& image,
                             const cv::Mat& integralImage,
                             const std::vector<float>& kpX,
                             const std::vector<float>& kpY,
                             const std::vector<int>& kpScaleIdx,
                             bool orientationNormalized,
                             const void* patternLookup,
                             const void* orientationPairs,
                             std::vector<uchar>& pointsValues,
                             std::vector<float>& angles )
{
    const int keypointCount = (int)kpScaleIdx.size();
    if( keypointCount == 0 ) {
        pointsValues.clear();
        angles.clear();
        return true;
    }

    if( kpX.size() != kpScaleIdx.size() || kpY.size() != kpScaleIdx.size() )
        return false;
    if( image.type() != CV_8UC1 || integralImage.type() != CV_32SC1 )
        return false;

    int deviceCount = 0;
    if( cudaGetDeviceCount(&deviceCount) != cudaSuccess || deviceCount <= 0 )
        return false;

    pointsValues.resize(keypointCount * CV_FREAK_NB_POINTS);
    angles.resize(keypointCount);

    bool ok = true;
    unsigned char* dImage = 0;
    int* dIntegral = 0;
    float* dKpX = 0;
    float* dKpY = 0;
    int* dKpScale = 0;
    PatternPoint* dPatternLookup = 0;
    OrientationPair* dOrientationPairs = 0;
    unsigned char* dPoints = 0;
    float* dAngles = 0;

    do {
        if( cudaMalloc((void**)&dImage, image.rows * image.step) != cudaSuccess ) { ok = false; break; }
        if( cudaMemcpy(dImage, image.data, image.rows * image.step, cudaMemcpyHostToDevice) != cudaSuccess ) { ok = false; break; }

        if( cudaMalloc((void**)&dIntegral, integralImage.rows * integralImage.step) != cudaSuccess ) { ok = false; break; }
        if( cudaMemcpy(dIntegral, integralImage.data, integralImage.rows * integralImage.step, cudaMemcpyHostToDevice) != cudaSuccess ) { ok = false; break; }

        if( cudaMalloc((void**)&dKpX, keypointCount * sizeof(float)) != cudaSuccess ) { ok = false; break; }
        if( cudaMemcpy(dKpX, &kpX[0], keypointCount * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ) { ok = false; break; }

        if( cudaMalloc((void**)&dKpY, keypointCount * sizeof(float)) != cudaSuccess ) { ok = false; break; }
        if( cudaMemcpy(dKpY, &kpY[0], keypointCount * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ) { ok = false; break; }

        if( cudaMalloc((void**)&dKpScale, keypointCount * sizeof(int)) != cudaSuccess ) { ok = false; break; }
        if( cudaMemcpy(dKpScale, &kpScaleIdx[0], keypointCount * sizeof(int), cudaMemcpyHostToDevice) != cudaSuccess ) { ok = false; break; }

        const size_t lookupCount = CV_FREAK_NB_SCALES * CV_FREAK_NB_ORIENTATION * CV_FREAK_NB_POINTS;
        if( cudaMalloc((void**)&dPatternLookup, lookupCount * sizeof(PatternPoint)) != cudaSuccess ) { ok = false; break; }
        if( cudaMemcpy(dPatternLookup, patternLookup, lookupCount * sizeof(PatternPoint), cudaMemcpyHostToDevice) != cudaSuccess ) { ok = false; break; }

        if( cudaMalloc((void**)&dOrientationPairs, CV_FREAK_NB_ORIENPAIRS * sizeof(OrientationPair)) != cudaSuccess ) { ok = false; break; }
        if( cudaMemcpy(dOrientationPairs, orientationPairs, CV_FREAK_NB_ORIENPAIRS * sizeof(OrientationPair), cudaMemcpyHostToDevice) != cudaSuccess ) { ok = false; break; }

        if( cudaMalloc((void**)&dPoints, pointsValues.size() * sizeof(unsigned char)) != cudaSuccess ) { ok = false; break; }
        if( cudaMalloc((void**)&dAngles, angles.size() * sizeof(float)) != cudaSuccess ) { ok = false; break; }

        const int blockSize = 128;
        const int gridSize = (keypointCount + blockSize - 1) / blockSize;
        freakPointsKernel<<<gridSize, blockSize>>>(
            dImage,
            image.rows,
            image.cols,
            image.step,
            dIntegral,
            integralImage.rows,
            integralImage.cols,
            integralImage.step,
            dKpX,
            dKpY,
            dKpScale,
            keypointCount,
            orientationNormalized,
            dPatternLookup,
            dOrientationPairs,
            dPoints,
            dAngles
        );

        if( cudaGetLastError() != cudaSuccess ) { ok = false; break; }
        if( cudaDeviceSynchronize() != cudaSuccess ) { ok = false; break; }

        if( cudaMemcpy(&pointsValues[0], dPoints, pointsValues.size() * sizeof(unsigned char), cudaMemcpyDeviceToHost) != cudaSuccess ) { ok = false; break; }
        if( cudaMemcpy(&angles[0], dAngles, angles.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess ) { ok = false; break; }
    } while( false );

    if( dImage ) cudaFree(dImage);
    if( dIntegral ) cudaFree(dIntegral);
    if( dKpX ) cudaFree(dKpX);
    if( dKpY ) cudaFree(dKpY);
    if( dKpScale ) cudaFree(dKpScale);
    if( dPatternLookup ) cudaFree(dPatternLookup);
    if( dOrientationPairs ) cudaFree(dOrientationPairs);
    if( dPoints ) cudaFree(dPoints);
    if( dAngles ) cudaFree(dAngles);

    if( !ok ) {
        pointsValues.clear();
        angles.clear();
    }

    return ok;
}

} // namespace cv
