// Reference double-precision ray/triangle intersection. Search all faces,
// including back faces, independently of the full-image acceleration structure.
#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdint>

extern "C" void first(const float *vertices, const uint32_t *indices, int nf,
                      const float *rays, int nr, double *depth, int *which) {
    #pragma omp parallel for num_threads(4)
    for (int ray = 0; ray < nr; ++ray) {
        const float *o = rays + ray * 6;
        const float *d = o + 3;
        double nearest = std::numeric_limits<double>::infinity();
        int winner = -1;
        for (int f=0; f<nf; ++f) {
            const float *a = vertices + 3*indices[3*f];
            const float *b = vertices + 3*indices[3*f+1];
            const float *c = vertices + 3*indices[3*f+2];
            double ab[3], ac[3], off[3], cross[3], q[3];
            for (int i=0; i<3; ++i) {
                ab[i]=double(b[i])-a[i]; ac[i]=double(c[i])-a[i]; off[i]=double(o[i])-a[i];
            }
            for (int i=0; i<3; ++i)
                cross[i]=d[(i+1)%3]*ac[(i+2)%3]-d[(i+2)%3]*ac[(i+1)%3];
            const double det=ab[0]*cross[0]+ab[1]*cross[1]+ab[2]*cross[2];
            if (std::abs(det)<1e-15) continue;
            const double u=(off[0]*cross[0]+off[1]*cross[1]+off[2]*cross[2])/det;
            if (u<0 || u>1) continue;
            for (int i=0; i<3; ++i)
                q[i]=off[(i+1)%3]*ab[(i+2)%3]-off[(i+2)%3]*ab[(i+1)%3];
            const double v=(d[0]*q[0]+d[1]*q[1]+d[2]*q[2])/det;
            if (v<0 || u+v>1) continue;
            const double t=(ac[0]*q[0]+ac[1]*q[1]+ac[2]*q[2])/det;
            if (t>=0 && t<nearest) {nearest=t; winner=f;}
        }
        depth[ray]=nearest;
        which[ray]=winner;
    }
}
