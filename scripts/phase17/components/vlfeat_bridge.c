/* Call the native VLFeat 0.9.21 operations used by single-scale gray PHOW. */
#include <math.h>
#include <stdlib.h>

#include "vl/dsift.h"
#include "vl/imopv.h"
#include "vl/mathop.h"

/* Input gray image is column-major, matching the PHOW MATLAB MEX entry. */
int phase17_phow(const float *image, int height, int width,
                  int capacity, int *centers_xy, vl_uint8 *descriptors) {
    const int bin_size = 8;
    const int step = 4;
    const int size = 128;
    const double sigma = 8.0 / 6.0;
    const int radius = 6;  /* ceil(4 sigma), as in the vl_imsmooth MEX */
    VlDsiftFilter *filter = vl_dsift_new_basic(height, width, step, bin_size);
    vl_dsift_set_flat_window(filter, VL_TRUE);
    vl_dsift_set_window_size(filter, 1.5);
    int count = vl_dsift_get_keypoint_num(filter);
    if (count > capacity) {
        vl_dsift_delete(filter);
        return -1;
    }
    if (count == 0) {
        vl_dsift_delete(filter);
        return 0;
    }

    size_t pixels = (size_t)height * (size_t)width;
    float *smoothed = malloc(2 * pixels * sizeof(*smoothed));
    if (smoothed == NULL) {
        vl_dsift_delete(filter);
        return -1;
    }
    float gaussian[13];
    float mass = 0.0F;
    for (int i = 0; i < 2 * radius + 1; ++i) {
        float scaled = (float) (((float) i - radius) / (sigma + VL_EPSILON_F));
        gaussian[i] = (float) exp(-0.5 * (scaled * scaled));
        mass += gaussian[i];
    }
    for (int i = 0; i < 2 * radius + 1; ++i) {
        gaussian[i] /= mass;
    }
    float *temporary = smoothed + pixels;
    unsigned int flags = VL_PAD_BY_CONTINUITY | VL_TRANSPOSE;
    vl_imconvcol_vf(temporary, width, image, height, width, height,
                    gaussian, -radius, radius, 1, flags);
    vl_imconvcol_vf(smoothed, height, temporary, width, height, width,
                    gaussian, -radius, radius, 1, flags);
    vl_dsift_process(filter, smoothed);
    const VlDsiftKeypoint *frames = vl_dsift_get_keypoints(filter);
    const float *native_descriptors = vl_dsift_get_descriptors(filter);
    for (int frame = 0; frame < count; ++frame) {
        centers_xy[2 * frame] = (int) frames[frame].y;
        centers_xy[2 * frame + 1] = (int) frames[frame].x;
        vl_uint8 *out = descriptors + size * frame;
        if (frames[frame].norm < 0.005) {
            for (int i = 0; i < size; ++i) {
                out[i] = 0;
            }
        } else {
            float transposed[128];
            vl_dsift_transpose_descriptor(transposed, native_descriptors + size * frame,
                                          8, 4, 4);
            for (int i = 0; i < size; ++i) {
                float value = 512.0F * transposed[i];
                out[i] = (vl_uint8) (value < 255.0F ? value : 255.0F);
            }
        }
    }
    free(smoothed);
    vl_dsift_delete(filter);
    return count;
}
