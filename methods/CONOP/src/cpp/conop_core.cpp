#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#ifdef _WIN32
#define CONOP_EXPORT __declspec(dllexport)
#else
#define CONOP_EXPORT
#endif

namespace {

constexpr double INF = std::numeric_limits<double>::infinity();

// ---------------------------------------------------------------------------
// Instance
// ---------------------------------------------------------------------------
// A sequence lists the 2*T events (2i = FAD of taxon i, 2i+1 = LAD of taxon i)
// from oldest (position 0) to youngest (position M-1).
//
// Range-extension misfit (Sadler & Cooper, 2003):
//   * Local ranges may only be lengthened: FAD moved down-section, LAD moved
//     up-section, and only to horizons where events were observed.
//   * A trial sequence is feasible iff every local event order can be made
//     consistent with the global sequence by such lengthening.  This yields
//     the bipartite precedence constraints  FAD(k) < LAD(i)  whenever, in
//     some section, the observed top of taxon i lies strictly above the
//     observed base of taxon k (T_i > B_k); taxon self-constraints
//     FAD(i) < LAD(i) are always present.
//   * For a fixed sequence and section, the minimum total extension is a
//     chain-constrained isotonic problem.  Each event in local sequence order
//     gets an adjusted position z (nondecreasing along the sequence):
//         FAD: z <= B, cost = B - z
//         LAD: z >= T, cost = z - T
//     It is solved exactly with the pool-adjacent-violators algorithm.
// ---------------------------------------------------------------------------
struct Instance {
    int T = 0, S = 0, M = 0;
    std::vector<int> xoff;        // S+1
    std::vector<double> x;        // sum H_s
    std::vector<int> lb;          // T*S local base horizon, -1 if absent
    std::vector<int> lt;          // T*S local top horizon, -1 if absent

    // Constraint graph (CSR):
    //   out_nbr[k]: LAD taxa i such that FAD(k) must precede LAD(i)
    //   in_nbr[i] : FAD taxa k that must precede LAD(i)
    std::vector<int> out_off, out_nbr;
    std::vector<int> in_off, in_nbr;

    // Event -> sections where the event is observed (CSR)
    std::vector<int> evt_sec_off, evt_secs;

    // Fixed slots for each section in the local-event buffer
    std::vector<int> sec_seg_off, sec_n;  // S+1, S
    int total_local = 0;
};

bool build_instance(Instance& I, int T, int S, int M, const int* xoff,
                    const double* x, const int* lb, const int* lt) {
    if (!(T > 0 && S > 0 && M == 2 * T)) return false;
    if (!xoff || !x || !lb || !lt) return false;
    I.T = T; I.S = S; I.M = M;
    I.xoff.assign(xoff, xoff + S + 1);
    if (I.xoff[0] != 0) return false;
    for (int s = 1; s <= S; ++s) {
        if (I.xoff[s] <= I.xoff[s - 1]) return false;
    }
    I.x.assign(x, x + I.xoff[S]);
    for (int s = 0; s < S; ++s) {
        int off = I.xoff[s], H = I.xoff[s + 1] - I.xoff[s];
        for (int h = 0; h < H; ++h) {
            if (!std::isfinite(I.x[off + h])) return false;
            if (h > 0 && !(I.x[off + h] > I.x[off + h - 1])) return false;
        }
    }
    I.lb.assign(lb, lb + (size_t)T * S);
    I.lt.assign(lt, lt + (size_t)T * S);
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < S; ++s) {
            int c = t * S + s;
            int H = I.xoff[s + 1] - I.xoff[s];
            if (I.lb[c] < 0) {
                if (I.lt[c] >= 0) return false;
                continue;
            }
            if (I.lt[c] < I.lb[c] || I.lt[c] >= H) return false;
        }
    }

    // Bipartite precedence graph from observed local ranges.
    I.out_off.assign(T + 1, 0);
    I.in_off.assign(T + 1, 0);
    std::vector<std::vector<int>> out(T), in(T);
    for (int k = 0; k < T; ++k) {
        for (int i = 0; i < T; ++i) {
            bool edge = (k == i);
            if (!edge) {
                for (int s = 0; s < S; ++s) {
                    int ck = k * S + s, ci = i * S + s;
                    if (I.lb[ck] >= 0 && I.lb[ci] >= 0 && I.lt[ci] > I.lb[ck]) {
                        edge = true;
                        break;
                    }
                }
            }
            if (edge) {
                out[k].push_back(i);
                in[i].push_back(k);
            }
        }
    }
    for (int k = 0; k < T; ++k) {
        I.out_off[k + 1] = I.out_off[k] + (int)out[k].size();
        I.in_off[k + 1] = I.in_off[k] + (int)in[k].size();
    }
    I.out_nbr.reserve(I.out_off[T]);
    for (const auto& v : out) I.out_nbr.insert(I.out_nbr.end(), v.begin(), v.end());
    I.in_nbr.reserve(I.in_off[T]);
    for (const auto& v : in) I.in_nbr.insert(I.in_nbr.end(), v.begin(), v.end());

    // Event -> sections containing the taxon of the event.
    I.evt_sec_off.assign(M + 1, 0);
    std::vector<std::vector<int>> evs(M);
    for (int e = 0; e < M; ++e) {
        int t = e / 2;
        for (int s = 0; s < S; ++s) {
            if (I.lb[t * S + s] >= 0) evs[e].push_back(s);
        }
        I.evt_sec_off[e + 1] = I.evt_sec_off[e] + (int)evs[e].size();
    }
    I.evt_secs.reserve(I.evt_sec_off[M]);
    for (const auto& v : evs) I.evt_secs.insert(I.evt_secs.end(), v.begin(), v.end());

    I.sec_seg_off.assign(S + 1, 0);
    I.sec_n.assign(S, 0);
    for (int s = 0; s < S; ++s) {
        int cnt = 0;
        for (int t = 0; t < T; ++t) if (I.lb[t * S + s] >= 0) cnt += 2;
        I.sec_n[s] = cnt;
        I.sec_seg_off[s + 1] = I.sec_seg_off[s] + cnt;
    }
    I.total_local = I.sec_seg_off[S];
    return true;
}

// ---------------------------------------------------------------------------
// Reusable workspace (no heap allocation inside the search loop)
// ---------------------------------------------------------------------------
struct Workspace {
    std::vector<int> fill;
    std::vector<int> loc;
    // PAVA block stacks
    std::vector<int> nF, nL, start, hL, hU, hstar;
    std::vector<double> sumB, sumT, L, U, mx;

    void init(const Instance& I) {
        fill.assign(I.S, 0);
        loc.assign(std::max(1, I.total_local), 0);
        int cap = I.M + 2;
        nF.assign(cap, 0); nL.assign(cap, 0); start.assign(cap, 0);
        hL.assign(cap, 0); hU.assign(cap, 0); hstar.assign(cap, 0);
        sumB.assign(cap, 0.0); sumT.assign(cap, 0.0);
        L.assign(cap, 0.0); U.assign(cap, 0.0); mx.assign(cap, 0.0);
    }
};

// Exact minimal range-extension misfit for one sequence.
// Returns false when the sequence violates the observed-order constraints.
// Optional outputs: per-section minimal cost, adjusted local base/top horizons.
bool evaluate_seq(const Instance& I, const std::vector<int>& seq, Workspace& ws,
                  double& out_total, double* out_sec_cost,
                  int* out_adj_lb, int* out_adj_lt) {
    const int S = I.S, T = I.T, M = I.M;
    std::fill(ws.fill.begin(), ws.fill.end(), 0);
    for (int p = 0; p < M; ++p) {
        int e = seq[p];
        int a = I.evt_sec_off[e], b = I.evt_sec_off[e + 1];
        for (int z = a; z < b; ++z) {
            int s = I.evt_secs[z];
            ws.loc[I.sec_seg_off[s] + ws.fill[s]++] = e;
        }
    }
    double total = 0.0;
    for (int s = 0; s < S; ++s) {
        const int n = I.sec_n[s];
        const int base = I.sec_seg_off[s];
        const int offx = I.xoff[s];
        int top = 0;
        bool ok = true;
        for (int j = 0; j < n; ++j) {
            int e = ws.loc[base + j];
            int t = e >> 1;
            int c = t * S + s;
            if ((e & 1) == 0) {
                int h = I.lb[c];
                double bv = I.x[offx + h];
                ws.nF[top] = 1; ws.nL[top] = 0;
                ws.sumB[top] = bv; ws.sumT[top] = 0.0;
                ws.L[top] = -INF; ws.U[top] = bv; ws.mx[top] = bv;
                ws.hL[top] = -1; ws.hU[top] = h; ws.hstar[top] = h;
                ws.start[top] = j;
            } else {
                int h = I.lt[c];
                double tv = I.x[offx + h];
                ws.nF[top] = 0; ws.nL[top] = 1;
                ws.sumB[top] = 0.0; ws.sumT[top] = tv;
                ws.L[top] = tv; ws.U[top] = INF; ws.mx[top] = tv;
                ws.hL[top] = h; ws.hU[top] = -1; ws.hstar[top] = h;
                ws.start[top] = j;
            }
            ++top;
            while (top >= 2 && ws.mx[top - 2] > ws.mx[top - 1]) {
                int a = top - 2, b = top - 1;
                ws.nF[a] += ws.nF[b];
                ws.nL[a] += ws.nL[b];
                ws.sumB[a] += ws.sumB[b];
                ws.sumT[a] += ws.sumT[b];
                if (ws.L[b] > ws.L[a]) { ws.L[a] = ws.L[b]; ws.hL[a] = ws.hL[b]; }
                if (ws.U[b] < ws.U[a]) { ws.U[a] = ws.U[b]; ws.hU[a] = ws.hU[b]; }
                if (ws.L[a] > ws.U[a]) { ok = false; break; }
                bool lad_more = ws.nL[a] > ws.nF[a];
                ws.mx[a] = lad_more ? ws.L[a] : ws.U[a];
                ws.hstar[a] = lad_more ? ws.hL[a] : ws.hU[a];
                --top;
            }
            if (!ok) break;
        }
        if (!ok) {
            if (out_sec_cost) for (int k = 0; k < S; ++k) out_sec_cost[k] = INF;
            out_total = INF;
            return false;
        }
        double sc = 0.0;
        for (int k = 0; k < top; ++k) {
            sc += ws.sumB[k] - ws.sumT[k] + (double)(ws.nL[k] - ws.nF[k]) * ws.mx[k];
        }
        if (sc < 0.0 && sc > -1e-7) sc = 0.0;
        if (out_sec_cost) out_sec_cost[s] = sc;
        total += sc;
        if (out_adj_lb || out_adj_lt) {
            for (int k = 0; k < top; ++k) {
                int end = (k + 1 < top) ? ws.start[k + 1] : n;
                int h = ws.hstar[k];
                for (int j = ws.start[k]; j < end; ++j) {
                    int e = ws.loc[base + j];
                    int t = e >> 1;
                    if ((e & 1) == 0) {
                        if (out_adj_lb) out_adj_lb[t * S + s] = h;
                    } else {
                        if (out_adj_lt) out_adj_lt[t * S + s] = h;
                    }
                }
            }
        }
    }
    out_total = total;
    return true;
}

inline double eval_cost(const Instance& I, const std::vector<int>& seq, Workspace& ws) {
    double total = 0.0;
    evaluate_seq(I, seq, ws, total, nullptr, nullptr, nullptr);
    return total;
}

// ---------------------------------------------------------------------------
// Constraint helpers
// ---------------------------------------------------------------------------
inline std::pair<int, int> valid_bounds(const Instance& I, const std::vector<int>& pos, int e) {
    if ((e & 1) == 0) {
        int k = e >> 1;
        int hi = I.M - 1;
        for (int z = I.out_off[k]; z < I.out_off[k + 1]; ++z) {
            int i = I.out_nbr[z];
            hi = std::min(hi, pos[2 * i + 1] - 1);
        }
        return {0, hi};
    }
    int i = e >> 1;
    int lo = 0;
    for (int z = I.in_off[i]; z < I.in_off[i + 1]; ++z) {
        int k = I.in_nbr[z];
        lo = std::max(lo, pos[2 * k] + 1);
    }
    return {lo, I.M - 1};
}

bool is_feasible(const Instance& I, const std::vector<int>& pos) {
    for (int k = 0; k < I.T; ++k) {
        int pk = pos[2 * k];
        for (int z = I.out_off[k]; z < I.out_off[k + 1]; ++z) {
            int i = I.out_nbr[z];
            if (pk >= pos[2 * i + 1]) return false;
        }
    }
    return true;
}

int validate_permutation(const Instance& I, const int* seq, std::vector<int>& pos) {
    if (!seq) return -11;
    pos.assign(I.M, -1);
    for (int p = 0; p < I.M; ++p) {
        int e = seq[p];
        if (e < 0 || e >= I.M || pos[e] >= 0) return -12;
        pos[e] = p;
    }
    return 0;
}

struct State {
    const Instance& I;
    std::vector<int> seq;
    std::vector<int> pos;
    double total = INF;
    explicit State(const Instance& inst) : I(inst) {}
};

int init_state(State& st, const std::vector<int>& s_in) {
    const Instance& I = st.I;
    if ((int)s_in.size() != I.M) return -11;
    st.seq = s_in;
    st.pos.assign(I.M, -1);
    for (int p = 0; p < I.M; ++p) {
        int e = st.seq[p];
        if (e < 0 || e >= I.M || st.pos[e] >= 0) return -12;
        st.pos[e] = p;
    }
    if (!is_feasible(I, st.pos)) return -4;
    return 0;
}

void move_event(State& st, int e, int q) {
    int p = st.pos[e];
    if (q > p) {
        while (st.pos[e] < q) {
            int pc = st.pos[e];
            int f = st.seq[pc + 1];
            st.seq[pc] = f;
            st.seq[pc + 1] = e;
            st.pos[f] = pc;
            st.pos[e] = pc + 1;
        }
    } else if (q < p) {
        while (st.pos[e] > q) {
            int pc = st.pos[e];
            int f = st.seq[pc - 1];
            st.seq[pc] = f;
            st.seq[pc - 1] = e;
            st.pos[f] = pc;
            st.pos[e] = pc - 1;
        }
    }
}

inline int next_int(std::mt19937_64& rng, int n) {
    return (int)(rng() % (uint64_t)n);
}
inline double next_u01(std::mt19937_64& rng) {
    return (double)(rng() >> 11) * (1.0 / 9007199254740992.0);
}

std::vector<int> random_split_sequence(int T, std::mt19937_64& rng) {
    std::vector<int> fads(T), lads(T);
    for (int i = 0; i < T; ++i) { fads[i] = 2 * i; lads[i] = 2 * i + 1; }
    for (int i = T - 1; i > 0; --i) {
        int j = next_int(rng, i + 1);
        std::swap(fads[i], fads[j]);
        j = next_int(rng, i + 1);
        std::swap(lads[i], lads[j]);
    }
    std::vector<int> seq;
    seq.reserve(2 * T);
    seq.insert(seq.end(), fads.begin(), fads.end());
    seq.insert(seq.end(), lads.begin(), lads.end());
    return seq;
}

}  // namespace

extern "C" {

CONOP_EXPORT int conop_version() { return 2; }

CONOP_EXPORT int conop_eval(
    int T, int S, int M, const int* xoff, const double* x, const int* lb, const int* lt,
    const int* seq, double* out_total, double* out_section_cost,
    int* out_adj_lb, int* out_adj_lt, int* out_feasible) {
    Instance I;
    if (!build_instance(I, T, S, M, xoff, x, lb, lt)) return -1;
    std::vector<int> pos;
    int rc = validate_permutation(I, seq, pos);
    if (rc != 0) return rc;
    if (out_section_cost) for (int s = 0; s < S; ++s) out_section_cost[s] = INF;
    if (out_adj_lb) for (int k = 0; k < T * S; ++k) out_adj_lb[k] = -1;
    if (out_adj_lt) for (int k = 0; k < T * S; ++k) out_adj_lt[k] = -1;
    if (!is_feasible(I, pos)) {
        if (out_total) *out_total = INF;
        if (out_feasible) *out_feasible = 0;
        return 0;
    }
    Workspace ws;
    ws.init(I);
    std::vector<int> seqv(seq, seq + M);
    double total = INF;
    bool ok = evaluate_seq(I, seqv, ws, total, out_section_cost, out_adj_lb, out_adj_lt);
    if (out_total) *out_total = total;
    if (out_feasible) *out_feasible = ok ? 1 : 0;
    return 0;
}

CONOP_EXPORT int conop_anneal(
    int T, int S, int M, const int* xoff, const double* x, const int* lb, const int* lt,
    const int* init_seq, long long max_iter, double t0, double t1,
    unsigned long long seed, int record_every, int pin_event, int pin_pos,
    int* out_final_seq, int* out_best_seq, double* out_final_cost, double* out_best_cost,
    int max_trace, long long* out_trace_iter, double* out_trace_cur,
    double* out_trace_best, double* out_trace_temp, long long* out_trace_len,
    long long* out_accept, long long* out_accept_bad, long long* out_improve) {
    Instance I;
    if (!build_instance(I, T, S, M, xoff, x, lb, lt)) return -1;
    if (max_iter <= 0 || record_every <= 0 || t0 <= 0.0 || t1 <= 0.0 || max_trace < 0) return -2;
    std::mt19937_64 rng(seed);
    std::vector<int> init;
    if (init_seq) init.assign(init_seq, init_seq + M);
    else {
        if (pin_event >= 0) return -3;
        init = random_split_sequence(T, rng);
    }
    State st(I);
    int rc = init_state(st, init);
    if (rc != 0) return rc;
    if (pin_event >= 0) {
        if (pin_event >= M || pin_pos < 0 || pin_pos >= M) return -5;
        if (st.pos[pin_event] != pin_pos) return -6;
    }
    Workspace ws;
    ws.init(I);
    st.total = eval_cost(I, st.seq, ws);
    if (!std::isfinite(st.total)) return -4;

    std::vector<int> best_seq = st.seq;
    double best_cost = st.total;
    long long accept = 0, accept_bad = 0, improve = 0, trace_len = 0;
    auto add_trace = [&](long long it, double cur, double best, double temp) {
        if (trace_len < max_trace) {
            if (out_trace_iter) out_trace_iter[trace_len] = it;
            if (out_trace_cur) out_trace_cur[trace_len] = cur;
            if (out_trace_best) out_trace_best[trace_len] = best;
            if (out_trace_temp) out_trace_temp[trace_len] = temp;
            ++trace_len;
        }
    };
    const double ratio = t1 / t0;
    const double cool = (max_iter > 1) ? std::pow(ratio, 1.0 / (double)(max_iter - 1)) : 1.0;
    double temp = t0;
    add_trace(0, st.total, best_cost, temp);

    for (long long it = 1; it <= max_iter; ++it) {
        int e = next_int(rng, M);
        if (e == pin_event) {
            temp *= cool;
            if (it % record_every == 0 || it == max_iter)
                add_trace(it, st.total, best_cost, temp);
            continue;
        }
        auto bd = valid_bounds(I, st.pos, e);
        int lo = bd.first, hi = bd.second;
        int p = st.pos[e];
        if (pin_event >= 0) {
            if (p < pin_pos) hi = std::min(hi, pin_pos - 1);
            else lo = std::max(lo, pin_pos + 1);
        }
        if (hi > lo) {
            int span = hi - lo;  // number of allowed positions minus one
            int q = lo + next_int(rng, span);
            if (q >= p) ++q;
            const double old_total = st.total;
            move_event(st, e, q);
            double new_total = eval_cost(I, st.seq, ws);
            bool ok_feasible = std::isfinite(new_total);
            double delta = new_total - old_total;
            bool ok = false;
            if (ok_feasible) {
                if (delta <= 0.0) ok = true;
                else {
                    double u = next_u01(rng);
                    if (temp > 1e-15 && u < std::exp(-delta / temp)) ok = true;
                }
            }
            if (ok) {
                st.total = new_total;
                ++accept;
                if (delta > 0.0) ++accept_bad;
                double tol = 1e-12 * std::max(1.0, std::fabs(best_cost));
                if (st.total < best_cost - tol) {
                    best_cost = st.total;
                    best_seq = st.seq;
                    ++improve;
                }
            } else {
                move_event(st, e, p);
            }
        }
        temp *= cool;
        if (it % record_every == 0 || it == max_iter)
            add_trace(it, st.total, best_cost, temp);
    }

    if (out_final_seq) std::memcpy(out_final_seq, st.seq.data(), sizeof(int) * (size_t)M);
    if (out_best_seq) std::memcpy(out_best_seq, best_seq.data(), sizeof(int) * (size_t)M);
    if (out_final_cost) *out_final_cost = st.total;
    if (out_best_cost) *out_best_cost = best_cost;
    if (out_trace_len) *out_trace_len = trace_len;
    if (out_accept) *out_accept = accept;
    if (out_accept_bad) *out_accept_bad = accept_bad;
    if (out_improve) *out_improve = improve;
    return 0;
}

CONOP_EXPORT int conop_explore(
    int T, int S, int M, const int* xoff, const double* x, const int* lb, const int* lt,
    const int* init_seq, double ref_cost, int K, const double* thresholds,
    long long max_iter, double t0, double t1, unsigned long long seed,
    int record_stride, int* out_final_seq, double* out_final_cost,
    int* out_min_pos, int* out_max_pos, long long* out_counts,
    long long* out_accept, long long* out_recorded) {
    Instance I;
    if (!build_instance(I, T, S, M, xoff, x, lb, lt)) return -1;
    if (max_iter <= 0 || K <= 0 || t0 <= 0.0 || t1 <= 0.0 || record_stride <= 0) return -2;
    if (!thresholds || !out_min_pos || !out_max_pos || !out_counts) return -2;
    State st(I);
    int rc = init_state(st, std::vector<int>(init_seq, init_seq + M));
    if (rc != 0) return rc;
    Workspace ws;
    ws.init(I);
    st.total = eval_cost(I, st.seq, ws);
    if (!std::isfinite(st.total)) return -4;

    std::mt19937_64 rng(seed);
    const int INFP = std::numeric_limits<int>::max();
    for (int k = 0; k < K; ++k) {
        for (int e = 0; e < M; ++e) {
            out_min_pos[(size_t)k * M + e] = INFP;
            out_max_pos[(size_t)k * M + e] = -INFP;
        }
        out_counts[k] = 0;
    }
    const double tol = 1e-9 * std::max(1.0, std::fabs(ref_cost));
    auto archive = [&](double cost, const std::vector<int>& pos) {
        for (int k = 0; k < K; ++k) {
            double lim = ref_cost * (1.0 + thresholds[k]);
            if (cost <= lim + tol) {
                int* mn = out_min_pos + (size_t)k * M;
                int* mx = out_max_pos + (size_t)k * M;
                for (int e = 0; e < M; ++e) {
                    int p = pos[e];
                    if (p < mn[e]) mn[e] = p;
                    if (p > mx[e]) mx[e] = p;
                }
                out_counts[k] += 1;
            }
        }
    };
    archive(st.total, st.pos);
    long long accept = 0, recorded = 1;
    const double ratio = t1 / t0;
    const double cool = (max_iter > 1) ? std::pow(ratio, 1.0 / (double)(max_iter - 1)) : 1.0;
    double temp = t0;
    for (long long it = 1; it <= max_iter; ++it) {
        int e = next_int(rng, M);
        auto bd = valid_bounds(I, st.pos, e);
        int lo = bd.first, hi = bd.second;
        int p = st.pos[e];
        bool accepted_now = false;
        if (hi > lo) {
            int span = hi - lo;
            int q = lo + next_int(rng, span);
            if (q >= p) ++q;
            const double old_total = st.total;
            move_event(st, e, q);
            double new_total = eval_cost(I, st.seq, ws);
            bool ok_feasible = std::isfinite(new_total);
            double delta = new_total - old_total;
            bool ok = false;
            if (ok_feasible) {
                if (delta <= 0.0) ok = true;
                else {
                    double u = next_u01(rng);
                    if (temp > 1e-15 && u < std::exp(-delta / temp)) ok = true;
                }
            }
            if (ok) {
                st.total = new_total;
                ++accept;
                accepted_now = true;
            } else {
                move_event(st, e, p);
            }
        }
        temp *= cool;
        if (accepted_now && (accept % record_stride == 0)) {
            archive(st.total, st.pos);
            ++recorded;
        }
    }
    if (out_final_seq) std::memcpy(out_final_seq, st.seq.data(), sizeof(int) * (size_t)M);
    if (out_final_cost) *out_final_cost = st.total;
    if (out_accept) *out_accept = accept;
    if (out_recorded) *out_recorded = recorded;
    return 0;
}

CONOP_EXPORT int conop_profiles(
    int T, int S, int M, const int* xoff, const double* x, const int* lb, const int* lt,
    const int* base_seq, double* out_profiles, int* out_bounds) {
    Instance I;
    if (!build_instance(I, T, S, M, xoff, x, lb, lt)) return -1;
    if (!base_seq || !out_profiles || !out_bounds) return -2;
    State st(I);
    int rc = init_state(st, std::vector<int>(base_seq, base_seq + M));
    if (rc != 0) return rc;
    Workspace ws;
    ws.init(I);
    double base_total = eval_cost(I, st.seq, ws);
    if (!std::isfinite(base_total)) return -4;
    const size_t MM = (size_t)M * M;
    for (size_t k = 0; k < MM; ++k) out_profiles[k] = INF;

    for (int e = 0; e < M; ++e) {
        auto bd = valid_bounds(I, st.pos, e);
        int lo = bd.first, hi = bd.second;
        out_bounds[(size_t)e * 2] = lo;
        out_bounds[(size_t)e * 2 + 1] = hi;
        int p = st.pos[e];
        move_event(st, e, lo);
        for (int q = lo; q <= hi; ++q) {
            if (q > lo) move_event(st, e, q);
            double c = eval_cost(I, st.seq, ws);
            out_profiles[(size_t)e * M + q] = c;  // INF if infeasible
        }
        move_event(st, e, p);
        double check = eval_cost(I, st.seq, ws);
        if (std::fabs(check - base_total) > 1e-6 * std::max(1.0, std::fabs(base_total))) {
            return -20;
        }
    }
    return 0;
}

}  // extern "C"
