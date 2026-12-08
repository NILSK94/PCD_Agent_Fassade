// Optional accelerator. All bounds and distances use double precision.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

using Vec = std::array<double, 3>;
Vec get(const double* p) { return {p[0], p[1], p[2]}; }
Vec sub(Vec a, Vec b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
double dot(Vec a, Vec b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }
Vec interpolate(Vec a, Vec b, double t) {
    return {a[0]+t*(b[0]-a[0]), a[1]+t*(b[1]-a[1]), a[2]+t*(b[2]-a[2])};
}

struct Box {
    Vec lo, hi;
    void extend(const Box& b) {
        for (int k = 0; k < 3; ++k) {
            lo[k] = std::min(lo[k], b.lo[k]);
            hi[k] = std::max(hi[k], b.hi[k]);
        }
    }
    double distance2(Vec p) const {
        double d = 0;
        for (int k = 0; k < 3; ++k) {
            const double gap = std::max({lo[k] - p[k], p[k] - hi[k], 0.0});
            d += gap * gap;
        }
        return d;
    }
};

double edge_distance2(Vec delta, Vec edge) {
    const double t = std::clamp(dot(delta, edge)/dot(edge, edge), 0.0, 1.0);
    const Vec gap = {delta[0]-t*edge[0], delta[1]-t*edge[1], delta[2]-t*edge[2]};
    return dot(gap, gap);
}

struct Triangle {
    Vec a, b, c, ab, ac, bc, normal;
    double normal2;
    Triangle(Vec x, Vec y, Vec z) : a(x), b(y), c(z) {
        ab = sub(b,a); ac = sub(c,a); bc = sub(c,b);
        normal = {ab[1]*ac[2]-ab[2]*ac[1], ab[2]*ac[0]-ab[0]*ac[2], ab[0]*ac[1]-ab[1]*ac[0]};
        normal2 = dot(normal, normal);
    }
    double distance2(Vec p) const {
        const Vec d = sub(p,a);
        const double u = (dot(ac,ac)*dot(d,ab)-dot(ab,ac)*dot(d,ac))/normal2;
        const double v = (dot(ab,ab)*dot(d,ac)-dot(ab,ac)*dot(d,ab))/normal2;
        if (u >= 0 && v >= 0 && u+v <= 1) {
            const double plane = dot(d,normal);
            return plane*plane/normal2;
        }
        return std::min({edge_distance2(d,ab), edge_distance2(d,ac), edge_distance2(sub(p,b),bc)});
    }
};

struct Tree {
    struct Node { Box bounds; int first, last, left, right; };
    std::vector<Box> boxes;
    std::vector<int> order;
    std::vector<Node> nodes;

    explicit Tree(std::vector<Box> input) : boxes(std::move(input)), order(boxes.size()) {
        std::iota(order.begin(), order.end(), 0);
        build(0, static_cast<int>(order.size()));
    }
    int build(int first, int last) {
        Box box = boxes[order[first]];
        for (int i = first+1; i < last; ++i) box.extend(boxes[order[i]]);
        const int node = static_cast<int>(nodes.size());
        nodes.push_back({box, first, last, -1, -1});
        if (last-first <= 8) return node;
        const Vec size = sub(box.hi,box.lo);
        const int axis = static_cast<int>(std::max_element(size.begin(),size.end())-size.begin());
        const int mid = first+(last-first)/2;
        std::nth_element(order.begin()+first, order.begin()+mid, order.begin()+last, [&](int x, int y) {
            return boxes[x].lo[axis]+boxes[x].hi[axis] < boxes[y].lo[axis]+boxes[y].hi[axis];
        });
        nodes[node].left = build(first,mid);
        nodes[node].right = build(mid,last);
        return node;
    }
    bool contains(Vec p, int index, const double* obbs) const {
        const Node& n = nodes[index];
        if (n.bounds.distance2(p) > 0) return false;
        if (n.left >= 0) return contains(p,n.left,obbs) || contains(p,n.right,obbs);
        for (int i = n.first; i < n.last; ++i) {
            const int item = order[i];
            if (boxes[item].distance2(p) > 0) continue;
            const double* frame = obbs + 21*item;
            const Vec delta = sub(p,get(frame+6));
            if (std::abs(dot(delta,get(frame+12))) <= frame[9]+1e-9 &&
                std::abs(dot(delta,get(frame+15))) <= frame[10]+1e-9 &&
                std::abs(dot(delta,get(frame+18))) <= frame[11]+1e-9) return true;
        }
        return false;
    }
    void nearest(Vec p, int index, double bound, const std::vector<Triangle>& tri, double& best, int& hit) const {
        if (bound > best) return;
        const Node& n = nodes[index];
        if (n.left < 0) {
            for (int i = n.first; i < n.last; ++i) {
                const int f = order[i];
                if (boxes[f].distance2(p) <= best) {
                    const double candidate = tri[f].distance2(p);
                    if (candidate < best) {
                        best = candidate;
                        hit = f;
                    }
                }
            }
            return;
        }
        const double dl = nodes[n.left].bounds.distance2(p), dr = nodes[n.right].bounds.distance2(p);
        if (dl < dr) {
            nearest(p,n.left,dl,tri,best,hit);
            nearest(p,n.right,dr,tri,best,hit);
        } else {
            nearest(p,n.right,dr,tri,best,hit);
            nearest(p,n.left,dl,tri,best,hit);
        }
    }
};

API void c2m_crop(const double* points, int n, const double* bounds, int count, std::uint8_t* out) {
    std::vector<Box> boxes;
    for (int j = 0; j < count; ++j) boxes.push_back({get(bounds+21*j), get(bounds+21*j+3)});
    const Tree tree(std::move(boxes));
    #pragma omp parallel for if(n >= 32768) num_threads(6)
    for (int i = 0; i < n; ++i) out[i] = tree.contains(get(points+3*i),0,bounds);
}

API void c2m_distances(const double* points, int n, const double* vertices, int count, double* out) {
    std::vector<Box> boxes;
    std::vector<Triangle> tri;
    const auto append = [&](Vec a, Vec b, Vec c) {
        tri.emplace_back(a,b,c);
        Box box{a,a};
        box.extend({b,b}); box.extend({c,c});
        boxes.push_back(box);
    };
    for (int j = 0; j < count; ++j) {
        const double* v = vertices+9*j;
        const Vec p[3] = {get(v),get(v+3),get(v+6)};
        const Vec edges[3] = {sub(p[0],p[1]),sub(p[1],p[2]),sub(p[2],p[0])};
        const Vec sizes = {dot(edges[0],edges[0]),dot(edges[1],edges[1]),dot(edges[2],edges[2])};
        const int s = static_cast<int>(std::min_element(sizes.begin(),sizes.end())-sizes.begin());
        const double longest = std::sqrt(*std::max_element(sizes.begin(),sizes.end()));
        // Divide long slender faces into coplanar strips to tighten the spatial bounds.
        const int strips = sizes[s]*16 < longest*longest
            ? std::clamp(static_cast<int>(std::ceil(longest/5)),1,64) : 1;
        const Vec a = p[(s+2)%3], b = p[s], c = p[(s+1)%3];
        Vec prev_b = a, prev_c = a;
        for (int k = 1; k <= strips; ++k) {
            const double t = static_cast<double>(k)/strips;
            const Vec next_b = k == strips ? b : interpolate(a,b,t);
            const Vec next_c = k == strips ? c : interpolate(a,c,t);
            append(prev_b,next_b,next_c);
            if (k > 1) append(prev_b,next_c,prev_c);
            prev_b = next_b;
            prev_c = next_c;
        }
    }
    const Tree tree(std::move(boxes));
    #pragma omp parallel if(n >= 8192) num_threads(8)
    {
        int hit = 0;
        #pragma omp for schedule(static)
        for (int i = 0; i < n; ++i) {
            const Vec p = get(points+3*i);
            double best = tri[hit].distance2(p);
            tree.nearest(p,0,0,tri,best,hit);
            out[i] = std::sqrt(best);
        }
    }
}
