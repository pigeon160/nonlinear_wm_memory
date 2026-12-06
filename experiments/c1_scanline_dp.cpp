// Fast C++17 implementation of the user-specified dynamic-active-group scanline bitmask DP
// with full backtracking (no rolling overwrite) for exact C1 interval selection.

#include <algorithm>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

struct ActiveItem {
    int gid;
    int64_t w;
    int iv_idx;
};

struct State {
    uint64_t mask;
    int32_t val;
    int64_t sum_w;
};

struct BackPtr {
    int32_t prev_idx;
    int32_t chosen_iv;  // -1 if none
};

}  // namespace

extern "C" int solve_c1_dp_cpp(
    int m,
    const int64_t* cap,
    int n_iv,
    const int* iv_l,
    const int* iv_r,
    const int64_t* iv_w,
    const int* iv_gid,
    int64_t max_states,
    int* out_selected,
    int64_t* out_peak_states
) {
    for (int i = 0; i < n_iv; ++i) {
        out_selected[i] = 0;
    }
    *out_peak_states = 1;
    if (n_iv == 0) {
        return 0;
    }

    // 1. Pre-filter individually infeasible intervals (w > min_{i in [l, r]} cap[i])
    std::vector<int> feasible;
    feasible.reserve(n_iv);
    for (int i = 0; i < n_iv; ++i) {
        int64_t seg_min = std::numeric_limits<int64_t>::max();
        for (int p = iv_l[i]; p <= iv_r[i]; ++p) {
            if (cap[p] < seg_min) seg_min = cap[p];
        }
        if (iv_w[i] <= seg_min) {
            feasible.push_back(i);
        }
    }
    if (feasible.empty()) {
        return 0;
    }

    // 2. Coordinate discretization
    std::vector<int> pts;
    pts.reserve(feasible.size() * 2);
    for (int idx : feasible) {
        pts.push_back(iv_l[idx]);
        pts.push_back(iv_r[idx] + 1);
    }
    std::sort(pts.begin(), pts.end());
    pts.erase(std::unique(pts.begin(), pts.end()), pts.end());

    const int n_pts = static_cast<int>(pts.size());
    const int n_segs = n_pts - 1;

    std::unordered_map<int, int> pt_to_idx;
    pt_to_idx.reserve(n_pts * 2);
    for (int i = 0; i < n_pts; ++i) {
        pt_to_idx[pts[i]] = i;
    }

    std::vector<std::vector<int>> enter_ev(n_pts);
    std::vector<std::vector<int>> leave_ev(n_pts);
    for (int idx : feasible) {
        enter_ev[pt_to_idx[iv_l[idx]]].push_back(idx);
        leave_ev[pt_to_idx[iv_r[idx] + 1]].push_back(idx);
    }

    // Precompute bottleneck capacity C_t = min_{i in [x_t, x_{t+1}-1]} cap[i]
    std::vector<int64_t> seg_caps(n_segs);
    for (int t = 0; t < n_segs; ++t) {
        int64_t mn = std::numeric_limits<int64_t>::max();
        for (int p = pts[t]; p < pts[t + 1]; ++p) {
            if (cap[p] < mn) mn = cap[p];
        }
        seg_caps[t] = mn;
    }

    std::vector<ActiveItem> active;
    active.reserve(64);

    std::vector<State> cur_states;
    cur_states.push_back({0ULL, 0, 0});

    // Full history (no rolling overwrite) for exact path recovery
    std::vector<std::vector<BackPtr>> history;
    history.reserve(feasible.size() + n_segs * 2);

    int64_t peak_states = 1;

    for (int t = 0; t < n_segs; ++t) {
        const int64_t c_t = seg_caps[t];

        // (a) Process all leave events at pts[t]
        if (!leave_ev[t].empty()) {
            std::unordered_set<int> leave_set(leave_ev[t].begin(), leave_ev[t].end());
            std::vector<int> keep_pos;
            std::vector<ActiveItem> new_active;
            keep_pos.reserve(active.size());
            new_active.reserve(active.size());
            for (int pos = 0; pos < static_cast<int>(active.size()); ++pos) {
                if (leave_set.find(active[pos].iv_idx) == leave_set.end()) {
                    keep_pos.push_back(pos);
                    new_active.push_back(active[pos]);
                }
            }

            struct Mapped {
                uint64_t nmask;
                int32_t val;
                int64_t nsw;
                int32_t old_idx;
            };
            std::vector<Mapped> mapped;
            mapped.reserve(cur_states.size());
            const int n_keep = static_cast<int>(keep_pos.size());
            for (int i = 0; i < static_cast<int>(cur_states.size()); ++i) {
                const uint64_t omask = cur_states[i].mask;
                uint64_t nmask = 0;
                int64_t nsw = 0;
                for (int np = 0; np < n_keep; ++np) {
                    const int op = keep_pos[np];
                    if ((omask >> op) & 1ULL) {
                        nmask |= (1ULL << np);
                        nsw += active[op].w;
                    }
                }
                mapped.push_back({nmask, cur_states[i].val, nsw, i});
            }

            // Sort by (nmask asc, val desc) and deduplicate by nmask keeping max val
            std::sort(mapped.begin(), mapped.end(), [](const Mapped& a, const Mapped& b) {
                if (a.nmask != b.nmask) return a.nmask < b.nmask;
                return a.val > b.val;
            });

            std::vector<State> next_states;
            std::vector<BackPtr> step_back;
            next_states.reserve(mapped.size());
            step_back.reserve(mapped.size());

            for (size_t i = 0; i < mapped.size(); ++i) {
                if (i == 0 || mapped[i].nmask != mapped[i - 1].nmask) {
                    next_states.push_back({mapped[i].nmask, mapped[i].val, mapped[i].nsw});
                    step_back.push_back({mapped[i].old_idx, -1});
                }
            }

            active.swap(new_active);
            cur_states.swap(next_states);
            history.push_back(std::move(step_back));
        }

        // (b) Process all enter events at pts[t]
        for (int idx : enter_ev[t]) {
            if (active.size() >= 64) {
                *out_peak_states = peak_states;
                return -1;
            }
            const int64_t w = iv_w[idx];
            const uint64_t bit = 1ULL << active.size();
            active.push_back({iv_gid[idx], w, idx});

            std::vector<State> next_states;
            std::vector<BackPtr> step_back;
            next_states.reserve(cur_states.size() * 2);
            step_back.reserve(cur_states.size() * 2);

            for (int i = 0; i < static_cast<int>(cur_states.size()); ++i) {
                const State& s = cur_states[i];
                // Option 0: skip
                next_states.push_back({s.mask, s.val, s.sum_w});
                step_back.push_back({i, -1});
                // Option 1: take (if within C_t)
                const int64_t nsw = s.sum_w + w;
                if (nsw <= c_t) {
                    next_states.push_back({s.mask | bit, s.val + 1, nsw});
                    step_back.push_back({i, idx});
                }
            }

            cur_states.swap(next_states);
            history.push_back(std::move(step_back));

            if (static_cast<int64_t>(cur_states.size()) > peak_states) {
                peak_states = static_cast<int64_t>(cur_states.size());
            }
            if (static_cast<int64_t>(cur_states.size()) > max_states) {
                *out_peak_states = peak_states;
                return -1;
            }
        }

        // (c) Enforce segment capacity constraint C_t
        bool need_filter = false;
        for (const auto& s : cur_states) {
            if (s.sum_w > c_t) {
                need_filter = true;
                break;
            }
        }
        if (need_filter) {
            std::vector<State> next_states;
            std::vector<BackPtr> step_back;
            next_states.reserve(cur_states.size());
            step_back.reserve(cur_states.size());
            for (int i = 0; i < static_cast<int>(cur_states.size()); ++i) {
                if (cur_states[i].sum_w <= c_t) {
                    next_states.push_back(cur_states[i]);
                    step_back.push_back({i, -1});
                }
            }
            cur_states.swap(next_states);
            history.push_back(std::move(step_back));
        }
    }

    *out_peak_states = peak_states;
    if (cur_states.empty()) {
        return 0;
    }

    int best_idx = 0;
    for (int i = 1; i < static_cast<int>(cur_states.size()); ++i) {
        if (cur_states[i].val > cur_states[best_idx].val) {
            best_idx = i;
        }
    }
    const int best_val = cur_states[best_idx].val;

    // Backtrack through history to recover exact selected intervals
    int cur_idx = best_idx;
    for (int h = static_cast<int>(history.size()) - 1; h >= 0; --h) {
        const BackPtr& bp = history[h][cur_idx];
        if (bp.chosen_iv >= 0) {
            out_selected[bp.chosen_iv] = 1;
        }
        cur_idx = bp.prev_idx;
    }

    return best_val;
}

extern "C" int count_c1_optima_cpp(
    int m,
    const int64_t* cap,
    int n_iv,
    const int* iv_l,
    const int* iv_r,
    const int64_t* iv_w,
    const int* iv_gid,
    int64_t max_states,
    double* out_num_optima
) {
    *out_num_optima = 0.0;
    if (n_iv == 0) {
        *out_num_optima = 1.0;
        return 0;
    }

    std::vector<int> feasible;
    feasible.reserve(n_iv);
    for (int i = 0; i < n_iv; ++i) {
        int64_t seg_min = std::numeric_limits<int64_t>::max();
        for (int p = iv_l[i]; p <= iv_r[i]; ++p) {
            if (cap[p] < seg_min) seg_min = cap[p];
        }
        if (iv_w[i] <= seg_min) {
            feasible.push_back(i);
        }
    }
    if (feasible.empty()) {
        *out_num_optima = 1.0;
        return 0;
    }

    std::vector<int> pts;
    pts.reserve(feasible.size() * 2);
    for (int idx : feasible) {
        pts.push_back(iv_l[idx]);
        pts.push_back(iv_r[idx] + 1);
    }
    std::sort(pts.begin(), pts.end());
    pts.erase(std::unique(pts.begin(), pts.end()), pts.end());

    const int n_pts = static_cast<int>(pts.size());
    const int n_segs = n_pts - 1;

    std::unordered_map<int, int> pt_to_idx;
    pt_to_idx.reserve(n_pts * 2);
    for (int i = 0; i < n_pts; ++i) {
        pt_to_idx[pts[i]] = i;
    }

    std::vector<std::vector<int>> enter_ev(n_pts), leave_ev(n_pts);
    for (int idx : feasible) {
        enter_ev[pt_to_idx[iv_l[idx]]].push_back(idx);
        leave_ev[pt_to_idx[iv_r[idx] + 1]].push_back(idx);
    }

    std::vector<int64_t> seg_caps(n_segs);
    for (int t = 0; t < n_segs; ++t) {
        int64_t mn = std::numeric_limits<int64_t>::max();
        for (int p = pts[t]; p < pts[t + 1]; ++p) {
            if (cap[p] < mn) mn = cap[p];
        }
        seg_caps[t] = mn;
    }

    struct CState {
        uint64_t mask;
        int32_t val;
        int64_t sum_w;
        double cnt;
    };

    std::vector<ActiveItem> active;
    std::vector<CState> cur_states;
    cur_states.push_back({0ULL, 0, 0, 1.0});

    for (int t = 0; t < n_segs; ++t) {
        const int64_t c_t = seg_caps[t];

        if (!leave_ev[t].empty()) {
            std::unordered_set<int> leave_set(leave_ev[t].begin(), leave_ev[t].end());
            std::vector<int> keep_pos;
            std::vector<ActiveItem> new_active;
            for (int pos = 0; pos < static_cast<int>(active.size()); ++pos) {
                if (leave_set.find(active[pos].iv_idx) == leave_set.end()) {
                    keep_pos.push_back(pos);
                    new_active.push_back(active[pos]);
                }
            }

            struct Mapped {
                uint64_t nmask;
                int32_t val;
                int64_t nsw;
                double cnt;
            };
            std::vector<Mapped> mapped;
            mapped.reserve(cur_states.size());
            const int n_keep = static_cast<int>(keep_pos.size());
            for (const auto& s : cur_states) {
                uint64_t nmask = 0;
                int64_t nsw = 0;
                for (int np = 0; np < n_keep; ++np) {
                    const int op = keep_pos[np];
                    if ((s.mask >> op) & 1ULL) {
                        nmask |= (1ULL << np);
                        nsw += active[op].w;
                    }
                }
                mapped.push_back({nmask, s.val, nsw, s.cnt});
            }

            std::sort(mapped.begin(), mapped.end(), [](const Mapped& a, const Mapped& b) {
                if (a.nmask != b.nmask) return a.nmask < b.nmask;
                return a.val > b.val;
            });

            std::vector<CState> next_states;
            next_states.reserve(mapped.size());
            for (size_t i = 0; i < mapped.size(); ++i) {
                if (next_states.empty() || mapped[i].nmask != next_states.back().mask) {
                    next_states.push_back({mapped[i].nmask, mapped[i].val, mapped[i].nsw, mapped[i].cnt});
                } else if (mapped[i].val == next_states.back().val) {
                    next_states.back().cnt += mapped[i].cnt;
                }
            }
            active.swap(new_active);
            cur_states.swap(next_states);
        }

        for (int idx : enter_ev[t]) {
            if (active.size() >= 64) return -1;
            const int64_t w = iv_w[idx];
            const uint64_t bit = 1ULL << active.size();
            active.push_back({iv_gid[idx], w, idx});

            std::vector<CState> next_states;
            next_states.reserve(cur_states.size() * 2);
            for (const auto& s : cur_states) {
                next_states.push_back(s);
                const int64_t nsw = s.sum_w + w;
                if (nsw <= c_t) {
                    next_states.push_back({s.mask | bit, s.val + 1, nsw, s.cnt});
                }
            }
            cur_states.swap(next_states);
            if (static_cast<int64_t>(cur_states.size()) > max_states) return -1;
        }

        std::vector<CState> filtered;
        filtered.reserve(cur_states.size());
        for (const auto& s : cur_states) {
            if (s.sum_w <= c_t) filtered.push_back(s);
        }
        cur_states.swap(filtered);
    }

    if (cur_states.empty()) {
        *out_num_optima = 1.0;
        return 0;
    }

    int best_val = cur_states[0].val;
    for (const auto& s : cur_states) {
        if (s.val > best_val) best_val = s.val;
    }
    double total_cnt = 0.0;
    for (const auto& s : cur_states) {
        if (s.val == best_val) total_cnt += s.cnt;
    }
    *out_num_optima = total_cnt;
    return best_val;
}

extern "C" int analyze_c1_optima_dag_cpp(
    int m,
    const int64_t* cap,
    int n_iv,
    const int* iv_l,
    const int* iv_r,
    const int64_t* iv_w,
    const int* iv_gid,
    int64_t max_states,
    double* out_num_optima,
    double* out_iv_freq,
    double* out_pair_freq
) {
    *out_num_optima = 0.0;
    for (int i = 0; i < n_iv; ++i) {
        out_iv_freq[i] = 0.0;
    }
    for (int i = 0; i < n_iv * n_iv; ++i) {
        out_pair_freq[i] = 0.0;
    }
    if (n_iv == 0) {
        *out_num_optima = 1.0;
        return 0;
    }

    std::vector<int> feasible;
    feasible.reserve(n_iv);
    for (int i = 0; i < n_iv; ++i) {
        int64_t seg_min = std::numeric_limits<int64_t>::max();
        for (int p = iv_l[i]; p <= iv_r[i]; ++p) {
            if (cap[p] < seg_min) seg_min = cap[p];
        }
        if (iv_w[i] <= seg_min) {
            feasible.push_back(i);
        }
    }
    if (feasible.empty()) {
        *out_num_optima = 1.0;
        return 0;
    }

    std::vector<int> pts;
    pts.reserve(feasible.size() * 2);
    for (int idx : feasible) {
        pts.push_back(iv_l[idx]);
        pts.push_back(iv_r[idx] + 1);
    }
    std::sort(pts.begin(), pts.end());
    pts.erase(std::unique(pts.begin(), pts.end()), pts.end());

    const int n_pts = static_cast<int>(pts.size());
    const int n_segs = n_pts - 1;

    std::unordered_map<int, int> pt_to_idx;
    pt_to_idx.reserve(n_pts * 2);
    for (int i = 0; i < n_pts; ++i) {
        pt_to_idx[pts[i]] = i;
    }

    std::vector<std::vector<int>> enter_ev(n_pts), leave_ev(n_pts);
    for (int idx : feasible) {
        enter_ev[pt_to_idx[iv_l[idx]]].push_back(idx);
        leave_ev[pt_to_idx[iv_r[idx] + 1]].push_back(idx);
    }

    std::vector<int64_t> seg_caps(n_segs);
    for (int t = 0; t < n_segs; ++t) {
        int64_t mn = std::numeric_limits<int64_t>::max();
        for (int p = pts[t]; p < pts[t + 1]; ++p) {
            if (cap[p] < mn) mn = cap[p];
        }
        seg_caps[t] = mn;
    }

    struct Edge {
        int32_t from_idx;
        int32_t to_idx;
    };
    struct Layer {
        int32_t num_to;
        int32_t enter_iv;  // >= 0 if this layer is an enter event for enter_iv; -1 otherwise
        std::vector<Edge> skip_edges;
        std::vector<Edge> take_edges;
    };

    std::vector<ActiveItem> active;
    std::vector<State> cur_states;
    cur_states.push_back({0ULL, 0, 0});

    std::vector<Layer> layers;
    layers.reserve(feasible.size() + n_segs * 2);
    std::vector<int> iv_enter_layer(n_iv, -1);

    for (int t = 0; t < n_segs; ++t) {
        const int64_t c_t = seg_caps[t];

        if (!leave_ev[t].empty()) {
            std::unordered_set<int> leave_set(leave_ev[t].begin(), leave_ev[t].end());
            std::vector<int> keep_pos;
            std::vector<ActiveItem> new_active;
            for (int pos = 0; pos < static_cast<int>(active.size()); ++pos) {
                if (leave_set.find(active[pos].iv_idx) == leave_set.end()) {
                    keep_pos.push_back(pos);
                    new_active.push_back(active[pos]);
                }
            }

            struct Mapped {
                uint64_t nmask;
                int32_t val;
                int64_t nsw;
                int32_t old_idx;
            };
            std::vector<Mapped> mapped;
            mapped.reserve(cur_states.size());
            const int n_keep = static_cast<int>(keep_pos.size());
            for (int i = 0; i < static_cast<int>(cur_states.size()); ++i) {
                uint64_t nmask = 0;
                int64_t nsw = 0;
                for (int np = 0; np < n_keep; ++np) {
                    const int op = keep_pos[np];
                    if ((cur_states[i].mask >> op) & 1ULL) {
                        nmask |= (1ULL << np);
                        nsw += active[op].w;
                    }
                }
                mapped.push_back({nmask, cur_states[i].val, nsw, i});
            }

            std::sort(mapped.begin(), mapped.end(), [](const Mapped& a, const Mapped& b) {
                if (a.nmask != b.nmask) return a.nmask < b.nmask;
                return a.val > b.val;
            });

            std::vector<State> next_states;
            Layer layer;
            layer.enter_iv = -1;
            layer.skip_edges.reserve(mapped.size());
            int32_t cur_max_val = 0;
            for (size_t i = 0; i < mapped.size(); ++i) {
                if (next_states.empty() || mapped[i].nmask != next_states.back().mask) {
                    next_states.push_back({mapped[i].nmask, mapped[i].val, mapped[i].nsw});
                    cur_max_val = mapped[i].val;
                    layer.skip_edges.push_back({mapped[i].old_idx, static_cast<int32_t>(next_states.size()) - 1});
                } else if (mapped[i].val == cur_max_val) {
                    layer.skip_edges.push_back({mapped[i].old_idx, static_cast<int32_t>(next_states.size()) - 1});
                }
            }
            layer.num_to = static_cast<int32_t>(next_states.size());
            layers.push_back(std::move(layer));
            active.swap(new_active);
            cur_states.swap(next_states);
        }

        for (int idx : enter_ev[t]) {
            if (active.size() >= 64) return -1;
            const int64_t w = iv_w[idx];
            const uint64_t bit = 1ULL << active.size();
            active.push_back({iv_gid[idx], w, idx});

            std::vector<State> next_states;
            next_states.reserve(cur_states.size() * 2);
            Layer layer;
            layer.enter_iv = idx;
            layer.skip_edges.reserve(cur_states.size());
            layer.take_edges.reserve(cur_states.size());

            for (int i = 0; i < static_cast<int>(cur_states.size()); ++i) {
                const State& s = cur_states[i];
                int32_t skip_to = static_cast<int32_t>(next_states.size());
                next_states.push_back(s);
                layer.skip_edges.push_back({i, skip_to});

                const int64_t nsw = s.sum_w + w;
                if (nsw <= c_t) {
                    int32_t take_to = static_cast<int32_t>(next_states.size());
                    next_states.push_back({s.mask | bit, s.val + 1, nsw});
                    layer.take_edges.push_back({i, take_to});
                }
            }
            layer.num_to = static_cast<int32_t>(next_states.size());
            iv_enter_layer[idx] = static_cast<int>(layers.size());
            layers.push_back(std::move(layer));
            cur_states.swap(next_states);
            if (static_cast<int64_t>(cur_states.size()) > max_states) return -1;
        }

        bool need_filter = false;
        for (const auto& s : cur_states) {
            if (s.sum_w > c_t) {
                need_filter = true;
                break;
            }
        }
        if (need_filter) {
            std::vector<State> next_states;
            next_states.reserve(cur_states.size());
            Layer layer;
            layer.enter_iv = -1;
            layer.skip_edges.reserve(cur_states.size());
            for (int i = 0; i < static_cast<int>(cur_states.size()); ++i) {
                if (cur_states[i].sum_w <= c_t) {
                    int32_t to = static_cast<int32_t>(next_states.size());
                    next_states.push_back(cur_states[i]);
                    layer.skip_edges.push_back({i, to});
                }
            }
            layer.num_to = static_cast<int32_t>(next_states.size());
            layers.push_back(std::move(layer));
            cur_states.swap(next_states);
        }
    }

    if (cur_states.empty()) {
        *out_num_optima = 1.0;
        return 0;
    }

    int best_val = cur_states[0].val;
    for (const auto& s : cur_states) {
        if (s.val > best_val) best_val = s.val;
    }

    const int L = static_cast<int>(layers.size());
    std::vector<std::vector<double>> ways_to_end(L + 1);
    ways_to_end[L].assign(cur_states.size(), 0.0);
    for (size_t i = 0; i < cur_states.size(); ++i) {
        if (cur_states[i].val == best_val) {
            ways_to_end[L][i] = 1.0;
        }
    }

    for (int h = L - 1; h >= 0; --h) {
        int num_from = (h == 0) ? 1 : layers[h - 1].num_to;
        ways_to_end[h].assign(num_from, 0.0);
        for (const auto& e : layers[h].skip_edges) {
            ways_to_end[h][e.from_idx] += ways_to_end[h + 1][e.to_idx];
        }
        for (const auto& e : layers[h].take_edges) {
            ways_to_end[h][e.from_idx] += ways_to_end[h + 1][e.to_idx];
        }
    }

    const double total_opt = ways_to_end[0][0];
    *out_num_optima = total_opt;
    if (total_opt <= 0.0) {
        return best_val;
    }

    // Forward ways from start (restricted to nodes with ways_to_end > 0)
    std::vector<std::vector<double>> ways_from_start(L + 1);
    ways_from_start[0].assign(1, 1.0);
    for (int h = 0; h < L; ++h) {
        ways_from_start[h + 1].assign(layers[h].num_to, 0.0);
        for (const auto& e : layers[h].skip_edges) {
            if (ways_to_end[h + 1][e.to_idx] > 0.0) {
                ways_from_start[h + 1][e.to_idx] += ways_from_start[h][e.from_idx];
            }
        }
        for (const auto& e : layers[h].take_edges) {
            if (ways_to_end[h + 1][e.to_idx] > 0.0) {
                ways_from_start[h + 1][e.to_idx] += ways_from_start[h][e.from_idx];
            }
        }
    }

    // Prune each layer's edges to only active optimal-DAG edges for fast pair propagation
    std::vector<std::vector<Edge>> opt_skip(L), opt_take(L);
    for (int h = 0; h < L; ++h) {
        for (const auto& e : layers[h].skip_edges) {
            if (ways_from_start[h][e.from_idx] > 0.0 && ways_to_end[h + 1][e.to_idx] > 0.0) {
                opt_skip[h].push_back(e);
            }
        }
        for (const auto& e : layers[h].take_edges) {
            if (ways_from_start[h][e.from_idx] > 0.0 && ways_to_end[h + 1][e.to_idx] > 0.0) {
                opt_take[h].push_back(e);
            }
        }
    }

    // 1. Marginal selection frequency per interval
    for (int i : feasible) {
        const int h = iv_enter_layer[i];
        double cnt = 0.0;
        for (const auto& e : opt_take[h]) {
            cnt += ways_from_start[h][e.from_idx] * ways_to_end[h + 1][e.to_idx];
        }
        out_iv_freq[i] = cnt / total_opt;
        out_pair_freq[i * n_iv + i] = out_iv_freq[i];
    }

    // 2. Pairwise co-occurrence strength across all optimal solutions
    // Sort feasible intervals by their enter layer h_i
    std::vector<int> order = feasible;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return iv_enter_layer[a] < iv_enter_layer[b];
    });

    std::vector<double> cur_reach, next_reach;
    for (size_t idx_a = 0; idx_a < order.size(); ++idx_a) {
        const int a = order[idx_a];
        const int ha = iv_enter_layer[a];
        if (out_iv_freq[a] <= 0.0) continue;

        cur_reach.assign(layers[ha].num_to, 0.0);
        for (const auto& e : opt_take[ha]) {
            cur_reach[e.to_idx] += ways_from_start[ha][e.from_idx];
        }

        for (int h = ha + 1; h < L; ++h) {
            const int b = layers[h].enter_iv;
            if (b >= 0) {
                double co_cnt = 0.0;
                for (const auto& e : opt_take[h]) {
                    co_cnt += cur_reach[e.from_idx] * ways_to_end[h + 1][e.to_idx];
                }
                const double p_ab = co_cnt / total_opt;
                out_pair_freq[a * n_iv + b] = p_ab;
                out_pair_freq[b * n_iv + a] = p_ab;
            }
            next_reach.assign(layers[h].num_to, 0.0);
            for (const auto& e : opt_skip[h]) {
                next_reach[e.to_idx] += cur_reach[e.from_idx];
            }
            for (const auto& e : opt_take[h]) {
                next_reach[e.to_idx] += cur_reach[e.from_idx];
            }
            cur_reach.swap(next_reach);
        }
    }

    return best_val;
}
