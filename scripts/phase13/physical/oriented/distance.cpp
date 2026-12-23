// Certified primal/dual distance brackets for a translated convex primitive and a triangle.
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

using Vec = std::array<double, 3>;
using Tri = std::array<Vec, 3>;
using Mat = std::array<Vec, 3>;
constexpr double tol = 1e-7;

Vec operator+(Vec a, Vec b) { return {a[0]+b[0], a[1]+b[1], a[2]+b[2]}; }
Vec operator-(Vec a, Vec b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2]}; }
Vec operator*(Vec a, double s) { return {a[0]*s, a[1]*s, a[2]*s}; }
double dot(Vec a, Vec b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
double norm(Vec a) { return std::sqrt(dot(a, a)); }
Vec vec(const double* p) { return {p[0], p[1], p[2]}; }

struct Primitive {
    int kind, axis;
    Vec size, start, finish;
    Mat rotation; // columns in world coordinates

    Vec support(Vec d, double erosion) const {
        Vec local {dot(rotation[0],d), dot(rotation[1],d), dot(rotation[2],d)};
        Vec tip {};
        if (kind == 0) {
            for (int i=0; i<3; ++i) tip[i] = std::copysign(size[i]-erosion, local[i]);
        } else if (kind == 1) {
            double axial = local[axis];
            local[axis] = 0;
            double radial = norm(local);
            if (radial) tip = local * ((size[0]-erosion)/radial);
            tip[axis] = std::copysign(size[1]-erosion, axial);
        } else {
            double length = norm(local);
            if (length) tip = local * ((size[0]-erosion)/length);
        }
        Vec center = dot(start,d) > dot(finish,d) ? start : finish;
        return center + rotation[0]*tip[0] + rotation[1]*tip[1] + rotation[2]*tip[2];
    }
};

struct Vertex { Vec w, a, b; };

Vertex support(const Primitive& shape, const Tri& triangle, Vec d, double erosion) {
    Vec a = shape.support(d, erosion);
    Vec b = triangle[0];
    for (int i=1; i<3; ++i) if (dot(triangle[i],d) < dot(b,d)) b = triangle[i];
    return {a-b,a,b};
}

// Solve the tiny projection system via partial pivoting. A skipped rank-deficient
// face still has feasible proper subfaces, so the reported upper bound survives.
bool eliminate(double g[3][4], int n) {
    for (int i=0; i<n; ++i) {
        int pivot = i;
        for (int j=i+1; j<n; ++j) if (std::abs(g[j][i]) > std::abs(g[pivot][i])) pivot=j;
        if (std::abs(g[pivot][i]) < 1e-24) return false;
        for (int k=0; k<=n; ++k) std::swap(g[i][k],g[pivot][k]);
        double scale = g[i][i];
        for (int k=i; k<=n; ++k) g[i][k] /= scale;
        for (int j=0; j<n; ++j) if (j!=i) {
            double x = g[j][i];
            for (int k=i; k<=n; ++k) g[j][k] -= x*g[i][k];
        }
    }
    return true;
}

Vertex nearest(std::array<Vertex,5>& points, int& n) {
    double best = std::numeric_limits<double>::infinity();
    Vertex witness {};
    std::array<double,5> best_weights {};
    for (int mask=1; mask<(1<<n); ++mask) {
        int ids[5], size=0;
        for (int i=0; i<n; ++i) if (mask&(1<<i)) ids[size++]=i;
        if (size>4) continue; // Caratheodory's theorem in three dimensions
        Vec origin = points[ids[0]].w;
        Vec axes[3];
        int dimension=size-1;
        double gram[3][4] {};
        for (int i=0;i<dimension;++i) axes[i]=points[ids[i+1]].w-origin;
        for (int i=0;i<dimension;++i) {
            for (int j=0;j<dimension;++j) gram[i][j]=dot(axes[i],axes[j]);
            gram[i][dimension]=-dot(axes[i],origin);
        }
        if (!eliminate(gram,dimension)) continue;
        double weight[4]={1,0,0,0};
        for (int i=0;i<dimension;++i) { weight[i+1]=gram[i][dimension]; weight[0]-=weight[i+1]; }
        if (*std::min_element(weight,weight+size) < -1e-11) continue;
        double total=0;
        for (int i=0;i<size;++i) { weight[i]=std::max(0.,weight[i]); total+=weight[i]; }
        Vec a {}, b {};
        for (int i=0;i<size;++i) { a=a+points[ids[i]].a*(weight[i]/total); b=b+points[ids[i]].b*(weight[i]/total); }
        double squared=dot(a-b,a-b);
        if (squared<best) {
            best=squared;
            witness={a-b,a,b};
            best_weights.fill(0);
            for (int i=0;i<size;++i) best_weights[ids[i]]=weight[i];
        }
    }
    int active=0;
    for (int i=0;i<n;++i) if (best_weights[i]>1e-13) points[active++]=points[i];
    n=active;
    return witness;
}

struct Bracket { double lower, upper; Vec a, b; };

Bracket distance(const Primitive& shape, const Tri& triangle, double erosion) {
    Vec seed=triangle[0]-shape.start;
    if (norm(seed)<tol) seed={1,0,0};
    std::array<Vertex,5> vertices {support(shape,triangle,seed,erosion)};
    int n=1;
    double lower=0;
    Vertex closest=vertices[0];
    for (int i=0;i<100;++i) {
        double upper=norm(closest.w);
        if (upper<=tol) break;
        Vec unit=closest.w*(1./upper);
        Vertex extreme=support(shape,triangle,unit*(-1.),erosion);
        lower=std::max(lower,dot(unit,extreme.w));
        if (upper-lower<=tol) break;
        vertices[n++]=extreme;
        Vertex previous=closest;
        closest=nearest(vertices,n);
        if (norm(closest.w)>=upper) { closest=previous; break; }
    }
    return {std::max(0.,lower-tol),norm(closest.w)+tol,closest.a,closest.b};
}

extern "C" int check_triangles(int kind, int axis, const double* dimensions, const double* first,
                               const double* last, const double* rot, int count, const double* triangles,
                               const double* proxy, double cap, double erosion, double* result) {
    Primitive shape {kind,axis,vec(dimensions),vec(first),vec(last),{vec(rot),vec(rot+3),vec(rot+6)}};
    double lower=cap, upper=cap;
    int witness=-1;
    bool overlaps=false;
    for (int i=0;i<count;++i) {
        if (proxy[i]>upper) { lower=std::min(lower,proxy[i]); break; }
        const double* p=triangles+9*i;
        Tri triangle {vec(p),vec(p+3),vec(p+6)};
        Bracket d=distance(shape,triangle,0);
        lower=std::min(lower,d.lower);
        if (d.upper<=2*tol) {
            Bracket inner=distance(shape,triangle,erosion);
            if (inner.upper<=erosion/10) {
                overlaps=true;
                lower=0;
                for (int j=0;j<3;++j) result[9+j]=inner.b[j];
                result[12]=erosion-inner.upper;
            }
        }
        if (d.upper<upper || overlaps) {
            witness=i;
            upper=d.upper;
            for (int j=0;j<3;++j) { result[3+j]=d.a[j]; result[6+j]=d.b[j]; }
        }
        if (overlaps) break;
    }
    result[0]=lower;
    result[1]=witness>=0 ? upper : std::numeric_limits<double>::infinity();
    result[2]=overlaps ? 1. : 0.;
    return witness;
}
