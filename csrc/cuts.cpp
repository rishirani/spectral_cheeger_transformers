// Cut routines shared by every method. Graphs are unweighted, undirected and in CSR form.
// A cut is an int8 array x with x[u] in {0,1}.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <vector>
using i32 = int32_t;
using i64 = int64_t;
using i8 = int8_t;

namespace {
struct Stat { i64 cut, vol, total; };

double ratio(i64 cut, i64 vol, i64 total) {
  i64 m = std::min(vol, total - vol);
  return m > 0 ? double(cut) / double(m) : std::numeric_limits<double>::infinity();
}

Stat stat(i32 n, const i32* ptr, const i32* idx, const i8* x) {
  i64 cut = 0, vol = 0;
  for (i32 u = 0; u < n; ++u) if (x[u]) {
    vol += ptr[u + 1] - ptr[u];
    for (i32 e = ptr[u]; e < ptr[u + 1]; ++e) cut += !x[idx[e]];
  }
  return {cut, vol, (i64)ptr[n]};
}

// Maximum flow (Dinic), iterative.
struct Dinic {
  struct Arc { i32 to; i64 cap; };
  std::vector<Arc> arcs;            // arc e and its reverse e^1
  std::vector<std::vector<i32>> out;
  std::vector<i32> level, it, queue, path;
  explicit Dinic(i32 n) : out(n), level(n), it(n) {}
  void add(i32 a, i32 b, i64 cab, i64 cba) {
    out[a].push_back((i32)arcs.size()); arcs.push_back({b, cab});
    out[b].push_back((i32)arcs.size()); arcs.push_back({a, cba});
  }
  bool bfs(i32 s, i32 t) {
    std::fill(level.begin(), level.end(), -1);
    queue.clear(); queue.push_back(s); level[s] = 0;
    for (size_t q = 0; q < queue.size(); ++q)
      for (i32 e : out[queue[q]])
        if (arcs[e].cap > 0 && level[arcs[e].to] < 0) {
          level[arcs[e].to] = level[queue[q]] + 1; queue.push_back(arcs[e].to);
        }
    return level[t] >= 0;
  }
  i64 run(i32 s, i32 t) {
    i64 flow = 0;
    while (bfs(s, t)) {
      std::fill(it.begin(), it.end(), 0);
      path.clear();
      i32 u = s;
      for (;;) {
        if (u == t) {
          i64 f = std::numeric_limits<i64>::max();
          for (i32 e : path) f = std::min(f, arcs[e].cap);
          size_t keep = path.size();
          for (size_t i = 0; i < path.size(); ++i) {
            arcs[path[i]].cap -= f; arcs[path[i] ^ 1].cap += f;
            if (arcs[path[i]].cap == 0 && keep == path.size()) keep = i;
          }
          flow += f;
          u = arcs[path[keep] ^ 1].to;
          path.resize(keep);
          continue;
        }
        bool advanced = false;
        for (; it[u] < (i32)out[u].size(); ++it[u]) {
          i32 e = out[u][it[u]];
          if (arcs[e].cap > 0 && level[arcs[e].to] == level[u] + 1) {
            path.push_back(e); u = arcs[e].to; advanced = true; break;
          }
        }
        if (!advanced) {
          if (u == s) break;
          u = arcs[path.back() ^ 1].to; path.pop_back(); ++it[u];
        }
      }
    }
    return flow;
  }
};
}  // namespace

extern "C" {

double conductance(i32 n, const i32* ptr, const i32* idx, const i8* x) {
  Stat s = stat(n, ptr, idx, x);
  return ratio(s.cut, s.vol, s.total);
}

// Best of the n-1 threshold cuts of z.
double sweep(i32 n, const i32* ptr, const i32* idx, const double* z, i8* x) {
  std::vector<i32> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](i32 a, i32 b) { return z[a] < z[b] || (z[a] == z[b] && a < b); });
  std::fill(x, x + n, 0);
  i64 cut = 0, vol = 0; double best = std::numeric_limits<double>::infinity(); i32 arg = 1;
  for (i32 k = 0; k + 1 < n; ++k) {
    i32 u = order[k], inside = 0;
    for (i32 e = ptr[u]; e < ptr[u + 1]; ++e) inside += x[idx[e]];
    i64 d = ptr[u + 1] - ptr[u];
    cut += d - 2 * inside; vol += d; x[u] = 1;
    double r = ratio(cut, vol, ptr[n]);
    if (r < best) { best = r; arg = k + 1; }
  }
  std::fill(x, x + n, 0);
  for (i32 k = 0; k < arg; ++k) x[order[k]] = 1;
  return best;
}

// Single-node moves: pass over the nodes, apply every flip that lowers the conductance, until none does.
double moves(i32 n, const i32* ptr, const i32* idx, i8* x) {
  Stat s = stat(n, ptr, idx, x);
  double cur = ratio(s.cut, s.vol, s.total);
  std::vector<i32> across(n, 0);
  for (i32 u = 0; u < n; ++u)
    for (i32 e = ptr[u]; e < ptr[u + 1]; ++e) across[u] += x[u] != x[idx[e]];
  for (bool changed = true; changed;) {
    changed = false;
    for (i32 u = 0; u < n; ++u) {
      i64 d = ptr[u + 1] - ptr[u], cut = s.cut + d - 2 * across[u], vol = s.vol + (x[u] ? -d : d);
      double r = ratio(cut, vol, s.total);
      if (r < cur) {
        x[u] ^= 1; s.cut = cut; s.vol = vol; cur = r; changed = true;
        across[u] = (i32)d - across[u];
        for (i32 e = ptr[u]; e < ptr[u + 1]; ++e) across[idx[e]] += x[u] != x[idx[e]] ? 1 : -1;
      }
    }
  }
  return cur;
}

// MQI (Lang and Rao, 2004): while the side S of smaller volume has a subset of lower conductance, move to one.
// With a = |cut(S)| and c = vol(S), a minimum s-t cut minimizes c|cut(T)| - a vol(T) over subsets T of S.
double mqi(i32 n, const i32* ptr, const i32* idx, i8* x) {
  Stat s = stat(n, ptr, idx, x);
  if (s.vol == 0 || s.vol == s.total) return std::numeric_limits<double>::infinity();
  if (2 * s.vol > s.total) { for (i32 u = 0; u < n; ++u) x[u] ^= 1; s.vol = s.total - s.vol; }
  std::vector<i32> id(n);
  while (s.cut > 0) {
    i32 k = 0;
    for (i32 u = 0; u < n; ++u) id[u] = x[u] ? k++ : -1;
    Dinic g(k + 2);
    i64 need = 0;
    for (i32 u = 0; u < n; ++u) if (x[u]) {
      i64 b = 0;
      for (i32 e = ptr[u]; e < ptr[u + 1]; ++e) {
        i32 v = idx[e];
        if (!x[v]) ++b; else if (u < v) g.add(id[u], id[v], s.vol, s.vol);
      }
      i64 w = s.cut * (ptr[u + 1] - ptr[u]) - s.vol * b;
      if (w > 0) { g.add(k, id[u], w, 0); need += w; } else if (w < 0) g.add(id[u], k + 1, -w, 0);
    }
    if (g.run(k, k + 1) >= need) break;
    for (i32 u = 0; u < n; ++u) if (x[u] && g.level[id[u]] < 0) x[u] = 0;
    s = stat(n, ptr, idx, x);
  }
  return ratio(s.cut, s.vol, s.total);
}

// The refinement applied to every candidate of every method: MQI, moves, and MQI again if the moves helped.
double refine(i32 n, const i32* ptr, const i32* idx, i8* x) {
  double a = mqi(n, ptr, idx, x), b = moves(n, ptr, idx, x);
  return b < a ? mqi(n, ptr, idx, x) : a;
}

// Flip k nodes. connected: the k nodes nearest to a random endpoint of a cut edge. Otherwise: k random nodes.
void perturb(i32 n, const i32* ptr, const i32* idx, i8* x, i32 k, i32 connected, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::vector<i32> pick;
  if (connected) {
    std::vector<i32> boundary;
    for (i32 u = 0; u < n; ++u)
      for (i32 e = ptr[u]; e < ptr[u + 1]; ++e) if (x[u] != x[idx[e]]) { boundary.push_back(u); break; }
    i32 root = boundary.empty() ? i32(rng() % n) : boundary[rng() % boundary.size()];
    std::vector<char> seen(n, 0);
    std::vector<i32> nb;
    pick.push_back(root); seen[root] = 1;
    for (size_t q = 0; q < pick.size() && (i32)pick.size() < k; ++q) {
      nb.assign(idx + ptr[pick[q]], idx + ptr[pick[q] + 1]);
      std::shuffle(nb.begin(), nb.end(), rng);
      for (i32 v : nb) if (!seen[v] && (i32)pick.size() < k) { seen[v] = 1; pick.push_back(v); }
    }
  } else {
    pick.resize(n); std::iota(pick.begin(), pick.end(), 0);
    std::shuffle(pick.begin(), pick.end(), rng); pick.resize(std::min(k, n));
  }
  for (i32 u : pick) x[u] ^= 1;
}
}
