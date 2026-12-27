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

// MQI (Lang and Rao, 2004): the subset T of the side S of smaller volume with the lowest conductance.
//
// For l = |cut(S)| / vol(S), a subset is better than S if |cut(T)| - l vol(T) < 0. This is a minimum cut problem: node v
// has supply b_v - l d_v, with b_v its edges that leave S, and edges inside S carry one unit each way. Nodes from which
// no residual path leads to a node with negative supply are removed. Then l is lowered to the ratio of the rest, until
// nothing is left. As in the incremental parametric cut of Hochbaum (2024), the flow is kept from one l to the next:
// removed nodes have saturated their edges to the rest, which is what b_v gains when they leave, and a lower l only
// raises supplies. The flow is found by push-relabel with exact distances at the start of each step.
double mqi(i32 n, const i32* ptr, const i32* idx, i8* x) {
  Stat s = stat(n, ptr, idx, x);
  if (s.vol == 0 || s.vol == s.total) return std::numeric_limits<double>::infinity();
  if (2 * s.vol > s.total) { for (i32 u = 0; u < n; ++u) x[u] ^= 1; s.vol = s.total - s.vol; }
  if (s.cut == 0) return 0;
  // the graph inside S
  std::vector<i32> node, id(n, -1);
  for (i32 u = 0; u < n; ++u) if (x[u]) { id[u] = (i32)node.size(); node.push_back(u); }
  i32 k = (i32)node.size();
  std::vector<i32> start(k + 1, 0), to;
  std::vector<i64> supply(k), deg(k);
  const i64 unit = (i64(1) << 61) / s.total;  // fixed point; supplies stay below 2^62
  auto level_of = [&](i64 cut, i64 vol) { return (i64)((__int128)cut * unit / vol); };
  i64 l = level_of(s.cut, s.vol);
  for (i32 a = 0; a < k; ++a) {
    i32 u = node[a];
    i64 b = 0;
    for (i32 e = ptr[u]; e < ptr[u + 1]; ++e) if (id[idx[e]] >= 0) to.push_back(id[idx[e]]); else ++b;
    start[a + 1] = (i32)to.size();
    deg[a] = ptr[u + 1] - ptr[u];
    supply[a] = b * unit - l * deg[a];
  }
  std::vector<i32> back(to.size()), next(start.begin(), start.end() - 1);
  for (i32 a = 0; a < k; ++a)  // neighbors are sorted, so the edges into c arrive in the order of c's own list
    for (i32 e = start[a]; e < start[a + 1]; ++e) back[e] = next[to[e]]++;
  std::vector<i64> flow(to.size(), 0);
  std::vector<i32> dist(k), queue, active;
  std::vector<char> alive(k, 1), waiting(k, 0);
  auto distances = [&] {  // steps to the nearest negative supply in the residual graph; k if there is none
    queue.clear();
    for (i32 a = 0; a < k; ++a) { dist[a] = k; if (alive[a] && supply[a] < 0) { dist[a] = 0; queue.push_back(a); } }
    for (size_t h = 0; h < queue.size(); ++h) {
      i32 a = queue[h];
      for (i32 e = start[a]; e < start[a + 1]; ++e)
        if (i32 c = to[e]; alive[c] && dist[c] == k && flow[back[e]] < unit) { dist[c] = dist[a] + 1; queue.push_back(c); }
    }
  };
  while (true) {
    distances();
    active.clear();
    for (i32 a = 0; a < k; ++a) { next[a] = start[a]; waiting[a] = alive[a] && supply[a] > 0 && dist[a] < k; if (waiting[a]) active.push_back(a); }
    i64 work = 0;
    for (size_t h = 0; h < active.size(); ++h) {
      i32 a = active[h];
      waiting[a] = 0;
      while (supply[a] > 0 && dist[a] < k) {
        if (next[a] == start[a + 1]) {  // relabel
          i32 best = k;
          for (i32 e = start[a]; e < start[a + 1]; ++e) if (alive[to[e]] && flow[e] < unit) best = std::min(best, dist[to[e]] + 1);
          work += start[a + 1] - start[a];
          dist[a] = best; next[a] = start[a];
          continue;
        }
        i32 e = next[a], c = to[e];
        if (alive[c] && flow[e] < unit && dist[a] == dist[c] + 1) {
          i64 f = std::min(supply[a], unit - flow[e]);
          flow[e] += f; flow[back[e]] -= f; supply[a] -= f; supply[c] += f;
          if (supply[c] > 0 && !waiting[c] && dist[c] < k) { waiting[c] = 1; active.push_back(c); }
          if (supply[a] == 0) break;
        }
        ++next[a];
      }
      if (work > 4 * (i64)to.size() + k) {  // refresh the distances now and then
        work = 0;
        distances();
        std::vector<i32> rest;
        for (i32 a = 0; a < k; ++a) { next[a] = start[a]; waiting[a] = alive[a] && supply[a] > 0 && dist[a] < k; if (waiting[a]) rest.push_back(a); }
        active.swap(rest);
        h = (size_t)-1;
      }
    }
    distances();
    i64 vol = 0, cut = 0;
    i32 removed = 0;
    for (i32 a = 0; a < k; ++a) if (alive[a]) { if (dist[a] < k) vol += deg[a]; else ++removed; }
    if (vol == 0 || removed == 0) break;  // no better subset
    for (i32 a = 0; a < k; ++a) if (alive[a] && dist[a] == k) { alive[a] = 0; x[node[a]] = 0; }
    for (i32 a = 0; a < k; ++a) if (alive[a]) {
      cut += deg[a];
      for (i32 e = start[a]; e < start[a + 1]; ++e) cut -= alive[to[e]];
    }
    i64 lower = level_of(cut, vol);
    for (i32 a = 0; a < k; ++a) if (alive[a]) supply[a] += (l - lower) * deg[a];
    l = lower;
  }
  s = stat(n, ptr, idx, x);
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
