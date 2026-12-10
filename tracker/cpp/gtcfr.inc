// ===================== GT-CFR (Dec 9): growing-tree equilibrium search =====================
// Included inside fowtrack.cpp's anonymous namespace, after the search kernel.
//
// One decision = a two-player zero-sum game over our possible boards (Obscuro-style,
// one-sided: the opponent knows the board, we do not):
//   chance: board s with weight w_s
//   us:     one move for every board we cannot tell apart (an information set);
//           after our move a and the reply r we observe obs(after a) and obs(after r),
//           so the next information set is keyed by (parent set, a, obs, obs)
//   them:   a reply per board (they know it)
// The tree grows from the root by sampled simulations (GT-CFR): each simulation walks
// down by the current strategies (the exploring player mixes in uniform exploration)
// and expands the first unexpanded node it meets. Unexpanded nodes take a leaf value:
// the kernel's alpha-beta (perfect information from there on) at a fixed depth,
// converted to our win probability. The tree is solved by predictive CFR+
// (alternating updates, linearly weighted averages). Values are in [0, 1].

constexpr double G_KING = 50000.0, G_SCALE = 250.0;

inline double g_wp(double cp) {
    if (cp >= G_KING) return 1.0;
    if (cp <= -G_KING) return 0.0;
    cp = std::max(-3000.0, std::min(3000.0, cp));
    return 1.0 / (1.0 + std::exp(-cp / G_SCALE));
}

struct GObsKey {
    int parent, action;
    u64 o[16];
    bool operator==(const GObsKey& k) const {
        return parent == k.parent && action == k.action && std::memcmp(o, k.o, sizeof(o)) == 0;
    }
};
struct GObsKeyHash {
    size_t operator()(const GObsKey& k) const {
        u64 h = (u64)(uint32_t)k.parent * 0x9E3779B97F4A7C15ULL ^ (u64)(uint32_t)k.action * 0xC2B2AE3D27D4EB4FULL;
        for (int i = 0; i < 16; i++) {
            u64 x = k.o[i] + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
            x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL; x ^= x >> 27; x *= 0x94D049BB133111EBULL; x ^= x >> 31;
            h ^= x;
        }
        return (size_t)h;
    }
};

// What `side` sees of w (referee.observation): visible mask, own pieces, and the
// piece types (both colours) on visible squares.
inline void g_obs(const World& w, int side, u64* o) {
    const u64 v = vision(w, side);
    o[0] = v;
    o[1] = w.occ[side];
    for (int t = 0; t < 6; t++) o[2 + t] = w.bb[t] & v;
}

enum { G_US = 0, G_THEM = 1, G_TERM = 2 };

struct GNode {
    World w;
    int parent, first, n;   // children [first, first + n) once expanded (n = 0: leaf)
    int set;                // our information set (G_US nodes); regret offset (G_THEM nodes)
    int8_t type, expanded;
    double leaf, chance;    // leaf value; chance weight of the root board
    double rc, ru, v;       // reach (chance x theirs), reach (ours), value this pass
    int ts = -1;            // their information set (G_THEM nodes, opponent-infoset mode)
};

// Opponent information set (Stage A): their decisions grouped by what THEY observe; the
// nodes share one regret block at `off` (G_THEM node .set = off), so no other pass changes.
struct TSet {
    std::vector<Move> acts;
    std::vector<int> nodes;
    int off = -1;
};

struct GSet {
    std::vector<Move> acts;
    std::vector<int> hists;
    int off = -1;           // regret offset once expanded
    int parent = -1, action = -1, depth = 0;
    bool expanded = false, too_big = false;
    double ru = 0;          // our reach this pass (identical for every history: perfect recall)
};

struct GTCFR {
    int us;
    int leaf_depth, flags;
    long long leaf_nodes_cap;
    double eps;
    bool perfect = false;   // test mode: key our sets by the full board (perfect information)
    bool hist_level = true; // grow one history at a time (else whole sets)
    long long root_rr = 0;  // round-robin counter over root moves
    long long illegal_root = 0;
    std::mt19937_64 rng;
    std::vector<GNode> nodes;
    std::vector<GSet> sets;
    std::unordered_map<GObsKey, int, GObsKeyHash> set_index;
    // opponent information sets: key = (their previous set, or -(root history+1) at the root:
    // they know the root board; their previous reply; their view after it; their view after our move)
    bool opp_sets = false;
    // Stage C (Obscuro's gadgets, §B.2/C.1): the root boards are nodes 0..n_roots-1. Resolve: the
    // board comes with its prior (node chance) and the opponent may exit with alternate value
    // galt[i] (our units). Maxmargin (used while Resolve exits everywhere, i.e. we are safe):
    // the opponent picks the board, payoff = our value - galt[i]. gw = root weights this pass.
    bool gadget = false, force_mm = false;   // force_mm: Maxmargin throughout (diagnostic)
    int n_roots = 0, gmode = 0;
    long long mm_iters = 0;
    long long reused = 0, reused_roots = 0;   // tree reuse: nodes copied, roots that took over an old node
    std::vector<double> galt, gw, rQ, rM, rEnt, mQ, mM, mSig;
    void gadget_init(int n) {
        n_roots = n; gw.assign(n, 0.0);
        rQ.assign(2 * n, 0.0); rM.assign(2 * n, 0.0); rEnt.assign(n, 0.5);
        mQ.assign(n, 0.0); mM.assign(n, 0.0); mSig.assign(n, 1.0 / n);
    }
    void gadget_strategies() {
        bool safe = true;
        double ctot = 0;
        for (int i = 0; i < n_roots; i++) {
            double s2[2];
            rm_plus(&rQ[2 * i], &rM[2 * i], s2, 2);
            rEnt[i] = s2[0];
            if (s2[0] > 1e-9) safe = false;
            ctot += nodes[i].chance;
        }
        rm_plus(mQ.data(), mM.data(), mSig.data(), n_roots);
        gmode = (safe || force_mm) ? 1 : 0;
        if (gmode) mm_iters++;
        for (int i = 0; i < n_roots; i++) gw[i] = gmode ? mSig[i] * ctot : nodes[i].chance * rEnt[i];
    }
    void gadget_update() {          // after backward: nodes[i].v = our value of root board i
        double mval = 0;
        for (int i = 0; i < n_roots; i++) mval += mSig[i] * (nodes[i].v - galt[i]);
        for (int i = 0; i < n_roots; i++) {
            const double e = nodes[i].v, x = galt[i], c = nodes[i].chance;
            const double val = rEnt[i] * e + (1 - rEnt[i]) * x;
            const double re = c * (val - e), rx = c * (val - x);            // the opponent minimises
            rQ[2 * i] = std::max(0.0, rQ[2 * i] + re); rM[2 * i] = re;
            rQ[2 * i + 1] = std::max(0.0, rQ[2 * i + 1] + rx); rM[2 * i + 1] = rx;
            const double rm = mval - (nodes[i].v - galt[i]);
            mQ[i] = std::max(0.0, mQ[i] + rm); mM[i] = rm;
        }
    }
    std::vector<TSet> tsets;
    std::unordered_map<GObsKey, int, GObsKeyHash> tset_index;
    // regrets: ours per set (Q, m, S, sigma), theirs per G_THEM node
    std::vector<double> uQ, uM, uS, uSig, tQ, tM, tS, tSig;
    std::vector<double> root_fixed;     // NaN = search; else the value of that root move
    long long leaf_evals = 0, leaf_search_nodes = 0;
    int iters = 0;
    RCtx rc;

    GTCFR(int us_, int depth_, int flags_, double eps_, u64 seed)
        : us(us_), leaf_depth(depth_), flags(flags_), leaf_nodes_cap(0), eps(eps_), rng(seed) {
        std::memset(&rc, 0, sizeof(rc));
    }

    // deadline for growth; leaf_time = seconds spent in leaf searches (cost estimates)
    Clock::time_point deadline;
    double leaf_time = 0;
    long long skipped = 0;
    double per_leaf() const { return leaf_evals > 0 ? leaf_time / leaf_evals : 2e-4; }
    double left() const { return std::chrono::duration<double>(deadline - Clock::now()).count(); }

    // leaf evaluator: 0 = kernel search of depth leaf_depth, 1 = Stockfish depth sf_depth MultiPV
    // on the parent (one call per expansion), win prob = sigmoid(cp / sf_scale)
    // growth rule: 0 = round robin at the root, current strategy + eps uniform below;
    // 1 = Obscuro (one-sided GT-CFR): the exploring player samples 1/2 uniform over its current
    // support + 1/2 the PUCT argmax of u + C*var*sqrt(N)/(1+N_a) (per-infoset statistics, values
    // in [-1,1], two prior samples -1/+1); the other player samples its current strategy; nodes CFR
    // has not traversed yet ("New") are not descended into; new decisions start pure on the child
    // with the best leaf value.
    int explore_mode = 0;
    size_t new_from = 0;                       // nodes >= new_from: not yet traversed by CFR
    std::vector<double> sN, uAN, uAC, uAmu, uAM2, tN, tAN, tAC, tAmu, tAM2;
    int leaf_mode = 0, sf_depth = 1;
    // two-thread mode: CFR and growth share the tree under `mu`; growth releases it only
    // while it waits for Stockfish, so CFR runs during every engine call (no data races)
    std::mutex* mu = nullptr;
    std::atomic<bool>* grow_waiting = nullptr;
    double sf_scale = 300.0;
    long long sf_calls = 0, sf_fallback = 0;

    // Leaf values for the children `todo` (node index, move from w) of a node at board w.
    // Stockfish scores them all in one call; a child it does not list (castling through check,
    // legal in FoW only) gets the kernel value, as does everything if Stockfish is off or fails.
    void value_children(const World& w, const std::vector<std::pair<int, Move>>& todo, bool subset) {
        if (todo.empty()) return;
        if (leaf_mode == 1 && g_sf.ok) {
            const auto t0 = Clock::now();
            std::vector<Move> only;
            if (subset) for (const auto& km : todo) only.push_back(km.second);
            std::vector<std::pair<Move, double>> sc;
            if (mu) mu->unlock();
            const bool good = g_sf.score(w, sf_depth, subset ? &only : nullptr, sc);
            if (mu) { grow_waiting->store(true); mu->lock(); grow_waiting->store(false); }
            leaf_time += std::chrono::duration<double>(Clock::now() - t0).count();
            sf_calls++;
            if (good) {
                const bool mover_us = (int)w.turn == us;
                for (const auto& km : todo) {
                    bool found = false;
                    for (const auto& x : sc)
                        if (same_move(x.first, km.second)) {
                            const double p = 1.0 / (1.0 + std::exp(-x.second / sf_scale));
                            nodes[km.first].leaf = mover_us ? p : 1.0 - p;
                            leaf_evals++; found = true;
                            break;
                        }
                    if (!found) { sf_fallback++; nodes[km.first].leaf = leaf_value(nodes[km.first].w); }
                }
                return;
            }
        }
        for (const auto& km : todo) nodes[km.first].leaf = leaf_value(nodes[km.first].w);
    }

    double leaf_value(const World& w) {
        leaf_evals++;
        double t;
        if (s_terminal(w, us, &t)) return t > 0 ? 1.0 : 0.0;
        const auto t0 = Clock::now();
        const double v = leaf_search(w);
        leaf_time += std::chrono::duration<double>(Clock::now() - t0).count();
        return v;
    }

    double leaf_search(const World& w) {
        std::memset(&rc, 0, sizeof(rc));
        for (auto& kk : rc.killers) { kk[0] = {-1, -1, -1}; kk[1] = {-1, -1, -1}; }
        rc.side = us;
        rc.tt = flags & 1; rc.pvs = flags & 2; rc.nmp = flags & 4; rc.lmr = flags & 8; rc.fut = flags & 16;
        rc.max_nodes = 0;
        double best = 0;
        for (int d = 0; d <= leaf_depth; d++) {      // iterative deepening fills the TT and orders moves
            rc.max_nodes = (d > 0 && leaf_nodes_cap > 0) ? rc.nodes + leaf_nodes_cap : 0;
            rc.stop = false;
            double v = r_search(w, rc, d, -1e18, 1e18, 1, true);
            if (rc.stop) break;
            best = v;
        }
        leaf_search_nodes += rc.nodes;
        return g_wp(best);
    }

    // decided positions (a king is gone or the side to move can take it)
    bool decided(const World& w, double* val) {
        double t;
        if (!s_terminal(w, us, &t)) return false;
        *val = t > 0 ? 1.0 : 0.0;
        return true;
    }

    int add_node(const World& w, int parent, int type, double chance) {
        GNode g;
        g.w = w; g.parent = parent; g.first = -1; g.n = 0; g.set = -1; g.type = (int8_t)type; g.expanded = 0;
        g.leaf = 0; g.chance = chance; g.rc = g.ru = g.v = 0;
        nodes.push_back(g);
        return (int)nodes.size() - 1;
    }

    // Children (G_THEM) of one of our histories, for the set's actions.
    void expand_hist(int h) {
        const GSet& S = sets[nodes[h].set];
        const World w = nodes[h].w;
        const double ch = nodes[h].chance;
        std::vector<Move> legal;
        gen_moves(w, ~0ULL, ~0ULL, legal);
        const int first = (int)nodes.size();
        const bool root = S.parent < 0;
        std::vector<std::pair<int, Move>> todo;
        for (size_t a = 0; a < S.acts.size(); a++) {
            const Move& m = S.acts[a];
            bool ok = false;
            for (const Move& l : legal) if (same_move(l, m)) { ok = true; break; }
            World c = w;
            if (ok) push(c, m);
            int k = add_node(c, h, G_THEM, ch);
            double val;
            if (!ok) { nodes[k].type = G_TERM; nodes[k].leaf = 0.0; nodes[k].set = -2; if (root) illegal_root++; }  // illegal: forfeit
            else if (root && !std::isnan(root_fixed[a])) { nodes[k].type = G_TERM; nodes[k].leaf = root_fixed[a]; }
            else if (decided(c, &val)) { nodes[k].type = G_TERM; nodes[k].leaf = val; }
            else todo.push_back({k, m});
        }
        value_children(w, todo, root);
        nodes[h].first = first; nodes[h].n = (int)S.acts.size(); nodes[h].expanded = 1;
    }

    // History-level growth: the set takes its moves from the first history expanded in it;
    // its other histories stay leaves (their own leaf value) until a simulation reaches them.
    void init_set(int s, const World& w) {
        GSet& S = sets[s];
        if (S.expanded) return;
        gen_moves(w, ~0ULL, ~0ULL, S.acts);
        if (S.acts.empty()) return;
        S.off = (int)uQ.size();
        const size_t A = S.acts.size();
        uQ.resize(uQ.size() + A, 0.0); uM.resize(uM.size() + A, 0.0); uS.resize(uS.size() + A, 0.0);
        uSig.resize(uSig.size() + A, 1.0 / A);
        S.expanded = true;
    }

    void expand_set(int s) {
        GSet& S = sets[s];
        if (S.expanded) return;
        // actions: legal on every board of the set (in FoW they coincide)
        std::vector<Move> acts;
        bool first = true;
        std::vector<Move> legal;
        for (int h : S.hists) {
            gen_moves(nodes[h].w, ~0ULL, ~0ULL, legal);
            if (first) { acts = legal; first = false; continue; }
            std::vector<Move> keep;
            for (const Move& m : acts) for (const Move& l : legal) if (same_move(l, m)) { keep.push_back(m); break; }
            acts.swap(keep);
        }
        if (acts.empty()) return;          // leave as leaves
        S.acts = acts;
        S.off = (int)uQ.size();
        const size_t A = acts.size();
        uQ.resize(uQ.size() + A, 0.0); uM.resize(uM.size() + A, 0.0); uS.resize(uS.size() + A, 0.0);
        uSig.resize(uSig.size() + A, 1.0 / A);
        S.expanded = true;
        std::vector<int> hs = S.hists;     // expand_hist may grow `nodes`, not the list
        for (int h : hs) expand_hist(h);
    }

    void expand_them(int k) {
        GNode& n0 = nodes[k];
        if (n0.expanded || n0.type != G_THEM) return;
        const World w = n0.w;
        const double ch = n0.chance;
        const int ph = n0.parent;
        const int pset = nodes[ph].set;
        const int act = k - nodes[ph].first;
        u64 o1[8];
        g_obs(w, us, o1);
        std::vector<Move> replies, here;
        gen_moves(w, ~0ULL, ~0ULL, here);
        int ts = -1;
        if (opp_sets) {
            GObsKey tk;
            const int them = us == WHITE ? BLACK : WHITE;
            if (nodes[ph].parent < 0) { tk.parent = -(ph + 1); tk.action = -1; }
            else {
                const int kp = nodes[ph].parent;
                tk.parent = nodes[kp].ts; tk.action = ph - nodes[kp].first;
            }
            g_obs(nodes[ph].w, them, tk.o);
            g_obs(w, them, tk.o + 8);
            auto it = tset_index.find(tk);
            if (it == tset_index.end()) { ts = (int)tsets.size(); tsets.emplace_back(); tset_index.emplace(tk, ts); }
            else ts = it->second;
        }
        if (ts >= 0 && tsets[ts].off >= 0) replies = tsets[ts].acts;    // the set's moves (they coincide in FoW)
        else replies = here;
        if (replies.empty()) return;
        const int first = (int)nodes.size();
        const int depth = sets[pset].depth + 1;
        std::vector<int> joined;          // histories that joined an already expanded set
        std::vector<std::pair<int, Move>> todo;
        for (const Move& r : replies) {
            bool legal_here = ts < 0;
            if (!legal_here) for (const Move& l : here) if (same_move(l, r)) { legal_here = true; break; }
            World c = w;
            if (legal_here) push(c, r);
            int h = add_node(c, k, G_US, ch);
            double val;
            if (!legal_here) { nodes[h].type = G_TERM; nodes[h].leaf = 1.0; continue; }   // cannot happen in FoW; forfeit
            if (decided(c, &val)) { nodes[h].type = G_TERM; nodes[h].leaf = val; continue; }
            GObsKey key;
            key.parent = pset; key.action = act;
            std::memcpy(key.o, o1, sizeof(o1));
            g_obs(c, us, key.o + 8);
            if (perfect) {
                for (int t = 0; t < 6; t++) key.o[t] = c.bb[t];
                key.o[6] = c.occ[0]; key.o[7] = c.occ[1]; key.o[8] = c.castling;
                key.o[9] = (u64)(uint8_t)c.ep; key.o[10] = (u64)k;   // unique per parent node
                for (int t = 11; t < 16; t++) key.o[t] = 0;
            }
            auto it = set_index.find(key);
            int s;
            if (it == set_index.end()) {
                s = (int)sets.size();
                sets.emplace_back();
                sets[s].parent = pset; sets[s].action = act; sets[s].depth = depth;
                set_index.emplace(key, s);
            } else s = it->second;
            nodes[h].set = s;
            sets[s].hists.push_back(h);
            todo.push_back({h, r});
            if (sets[s].expanded && !hist_level) joined.push_back(h);
        }
        value_children(w, todo, false);
        GNode& n = nodes[k];
        const size_t R = replies.size();
        if (ts >= 0 && tsets[ts].off >= 0) n.set = tsets[ts].off;
        else {
            n.set = (int)tQ.size();
            tQ.resize(tQ.size() + R, 0.0); tM.resize(tM.size() + R, 0.0); tS.resize(tS.size() + R, 0.0);
            tSig.resize(tSig.size() + R, 1.0 / R);
            if (ts >= 0) { tsets[ts].off = n.set; tsets[ts].acts = replies; }
        }
        if (ts >= 0) tsets[ts].nodes.push_back(k);
        n.ts = ts;
        n.first = first; n.n = (int)R; n.expanded = 1;
        for (int h : joined) expand_hist(h);
    }

    // ---- tree reuse (Obscuro KLUSS carry-over) ----
    // Root history h (already added, set 0) takes over old node `o` of tree O (one of our nodes
    // after our played move and their reply): if o was expanded with all of this root's moves,
    // its subtree is copied with regrets and strategies, and the information sets are re-keyed
    // under the new indices (so new growth joins them); else h is expanded fresh. Returns the
    // number of nodes copied.
    long long adopt(const GTCFR& O, int h, int o) {
        const GNode& og = O.nodes[o];
        const GSet& S0 = sets[0];
        if (!og.expanded || og.set < 0 || O.sets[og.set].acts.empty()) { expand_hist(h); return 0; }
        const GSet& OS = O.sets[og.set];
        std::vector<int> jm(S0.acts.size(), -1);
        for (size_t a = 0; a < S0.acts.size(); a++)
            for (size_t j = 0; j < OS.acts.size(); j++)
                if (same_move(S0.acts[a], OS.acts[j])) { jm[a] = (int)j; break; }
        for (int j : jm) if (j < 0) { expand_hist(h); return 0; }
        const double ch = nodes[h].chance;
        std::vector<std::pair<int, int>> q;       // (old, new), BFS: parents before children
        const int first = (int)nodes.size();
        for (size_t a = 0; a < S0.acts.size(); a++) {
            const int oc = og.first + jm[a];
            int k = add_node(O.nodes[oc].w, h, O.nodes[oc].type, ch);
            if (!std::isnan(root_fixed[a]) && O.nodes[oc].type != G_TERM) { nodes[k].type = G_TERM; nodes[k].leaf = root_fixed[a]; continue; }
            q.push_back({oc, k});
        }
        nodes[h].first = first; nodes[h].n = (int)S0.acts.size(); nodes[h].expanded = 1;
        long long copied = 0;
        const int them = us == WHITE ? BLACK : WHITE;
        for (size_t qi = 0; qi < q.size(); qi++) {
            const int o2 = q[qi].first, n2 = q[qi].second;
            const GNode& on = O.nodes[o2];
            copied++;
            { GNode& nn = nodes[n2]; nn.leaf = on.leaf; nn.type = on.type; nn.set = on.set == -2 ? -2 : -1; }
            if (on.type == G_US) {                       // our history below the root: its set, re-keyed
                const int k = nodes[n2].parent, ph = nodes[k].parent;
                GObsKey key;
                key.parent = nodes[ph].set; key.action = k - nodes[ph].first;
                g_obs(nodes[k].w, us, key.o);
                g_obs(nodes[n2].w, us, key.o + 8);
                auto it = set_index.find(key);
                int s2;
                if (it == set_index.end()) {
                    s2 = (int)sets.size();
                    sets.emplace_back();
                    GSet& NS = sets[s2];
                    NS.parent = key.parent; NS.action = key.action; NS.depth = sets[key.parent].depth + 1;
                    set_index.emplace(key, s2);
                    if (on.set >= 0) {
                        const GSet& OS2 = O.sets[on.set];
                        NS.too_big = OS2.too_big;
                        if (OS2.expanded) {
                            NS.acts = OS2.acts; NS.off = (int)uQ.size(); NS.expanded = true;
                            const size_t A = OS2.acts.size();
                            uQ.insert(uQ.end(), O.uQ.begin() + OS2.off, O.uQ.begin() + OS2.off + A);
                            uM.insert(uM.end(), O.uM.begin() + OS2.off, O.uM.begin() + OS2.off + A);
                            uS.insert(uS.end(), O.uS.begin() + OS2.off, O.uS.begin() + OS2.off + A);
                            uSig.insert(uSig.end(), O.uSig.begin() + OS2.off, O.uSig.begin() + OS2.off + A);
                        }
                    }
                } else s2 = it->second;
                nodes[n2].set = s2;
                sets[s2].hists.push_back(n2);
                if (on.expanded && !sets[s2].expanded) continue;          // (cannot happen: set came from the same old set)
            } else if (on.type == G_THEM && on.expanded) {   // their decision: its regret block (shared per opponent set)
                const int R = on.n;
                int ts = -1;
                if (opp_sets) {
                    const int ph = nodes[n2].parent;
                    GObsKey tk;
                    if (nodes[ph].parent < 0) { tk.parent = -(ph + 1); tk.action = -1; }
                    else { const int kp = nodes[ph].parent; tk.parent = nodes[kp].ts; tk.action = ph - nodes[kp].first; }
                    g_obs(nodes[ph].w, them, tk.o);
                    g_obs(nodes[n2].w, them, tk.o + 8);
                    auto it = tset_index.find(tk);
                    if (it == tset_index.end()) { ts = (int)tsets.size(); tsets.emplace_back(); tset_index.emplace(tk, ts); }
                    else ts = it->second;
                }
                int off;
                if (ts >= 0 && tsets[ts].off >= 0 && (int)tsets[ts].acts.size() == R) off = tsets[ts].off;
                else {
                    off = (int)tQ.size();
                    tQ.insert(tQ.end(), O.tQ.begin() + on.set, O.tQ.begin() + on.set + R);
                    tM.insert(tM.end(), O.tM.begin() + on.set, O.tM.begin() + on.set + R);
                    tS.insert(tS.end(), O.tS.begin() + on.set, O.tS.begin() + on.set + R);
                    tSig.insert(tSig.end(), O.tSig.begin() + on.set, O.tSig.begin() + on.set + R);
                    if (ts >= 0 && tsets[ts].off < 0) {
                        tsets[ts].off = off;
                        if (on.ts >= 0) tsets[ts].acts = O.tsets[on.ts].acts;
                        else { tsets[ts].acts.clear(); for (int j = 0; j < R; j++) tsets[ts].acts.push_back(Move{-1, -1, -1}); }
                    }
                }
                nodes[n2].set = off; nodes[n2].ts = ts;
                if (ts >= 0) tsets[ts].nodes.push_back(n2);
            }
            if (on.expanded) {
                const int f2 = (int)nodes.size();
                for (int j = 0; j < on.n; j++) {
                    const int oc = on.first + j;
                    int c = add_node(O.nodes[oc].w, n2, O.nodes[oc].type, ch);
                    q.push_back({oc, c});
                }
                nodes[n2].first = f2; nodes[n2].n = on.n; nodes[n2].expanded = 1;
            }
        }
        return copied;
    }

    // ---- strategies ----
    static void rm_plus(const double* Q, const double* M, double* sig, size_t A) {
        double tot = 0;
        for (size_t a = 0; a < A; a++) { double x = std::max(0.0, Q[a] + M[a]); sig[a] = x; tot += x; }
        if (tot > 0) for (size_t a = 0; a < A; a++) sig[a] /= tot;
        else for (size_t a = 0; a < A; a++) sig[a] = 1.0 / A;
    }
    void our_strategies() {
        for (GSet& S : sets) if (S.expanded) rm_plus(&uQ[S.off], &uM[S.off], &uSig[S.off], S.acts.size());
    }
    void their_strategies() {
        for (GNode& n : nodes) if (n.type == G_THEM && n.expanded) rm_plus(&tQ[n.set], &tM[n.set], &tSig[n.set], n.n);
    }

    // ---- passes (children always have larger indices than parents) ----
    void forward(const double* usig, const double* tsig) {
        for (GSet& S : sets) S.ru = 0;
        for (size_t i = 0; i < nodes.size(); i++) {
            GNode& g = nodes[i];
            if (g.parent < 0) { g.rc = (gadget && (int)i < n_roots) ? gw[i] : g.chance; g.ru = 1.0; }
            // (in two-thread mode a node can exist before its parent is marked expanded: skip it)
            if (g.type == G_US && g.set >= 0 && (g.parent < 0 || nodes[g.parent].expanded)) sets[g.set].ru = g.ru;
            if (!g.expanded) continue;
            for (int j = 0; j < g.n; j++) {
                GNode& c = nodes[g.first + j];
                // below the root, our reach omits the root move: every root move's subtree is
                // solved (their replies are optimised even under moves we would not play)
                if (g.type == G_US) { c.rc = g.rc; c.ru = (sets[g.set].parent < 0 && !opp_sets) ? g.ru : g.ru * usig[sets[g.set].off + j]; }
                else { c.rc = g.rc * tsig[g.set + j]; c.ru = g.ru; }
            }
        }
    }
    // mode 0: strategies; mode 1: their best response (min)
    void backward(const double* usig, const double* tsig, int mode) {
        for (size_t i = nodes.size(); i-- > 0;) {
            GNode& g = nodes[i];
            if (!g.expanded) { g.v = g.leaf; continue; }
            double v = 0;
            if (g.type == G_US) {
                const double* s = usig + sets[g.set].off;
                for (int j = 0; j < g.n; j++) v += s[j] * nodes[g.first + j].v;
            } else if (mode == 1) {
                v = 1e18;
                for (int j = 0; j < g.n; j++) v = std::min(v, nodes[g.first + j].v);
            } else {
                const double* s = tsig + g.set;
                for (int j = 0; j < g.n; j++) v += s[j] * nodes[g.first + j].v;
            }
            g.v = v;
        }
    }

    void iterate() {
        iters++;
        new_from = nodes.size();
        const double wt = (double)iters;
        // ours
        our_strategies(); their_strategies();
        if (gadget) gadget_strategies();
        forward(uSig.data(), tSig.data());
        backward(uSig.data(), tSig.data(), 0);
        std::vector<double> cf(uQ.size(), 0.0), base(sets.size(), 0.0);
        for (GNode& g : nodes) {
            if (g.type != G_US || !g.expanded) continue;
            const GSet& S = sets[g.set];
            for (int j = 0; j < g.n; j++) cf[S.off + j] += g.rc * nodes[g.first + j].v;
            base[g.set] += g.rc * g.v;
        }
        for (size_t s = 0; s < sets.size(); s++) {
            GSet& S = sets[s];
            if (!S.expanded) continue;
            for (size_t a = 0; a < S.acts.size(); a++) {
                double r = cf[S.off + a] - base[s];
                uQ[S.off + a] = std::max(0.0, uQ[S.off + a] + r);
                uM[S.off + a] = r;
                uS[S.off + a] += wt * S.ru * uSig[S.off + a];
            }
        }
        // theirs, against our updated strategies
        our_strategies();
        forward(uSig.data(), tSig.data());
        backward(uSig.data(), tSig.data(), 0);
        // (regrets summed over the nodes of an information set first; one node per set when not opp_sets)
        std::vector<double> rsum(tQ.size(), 0.0), rthem(tQ.size(), -1.0);
        for (GNode& g : nodes) {
            if (g.type != G_THEM || !g.expanded) continue;
            const double reach_not_them = g.chance * g.ru, reach_them = g.chance > 0 ? g.rc / g.chance : 0;
            for (int j = 0; j < g.n; j++) {
                rsum[g.set + j] += reach_not_them * (g.v - nodes[g.first + j].v);      // they minimise
                rthem[g.set + j] = reach_them;                                          // same over a set (perfect recall)
            }
        }
        for (size_t x = 0; x < tQ.size(); x++) {
            if (rthem[x] < 0) continue;
            tQ[x] = std::max(0.0, tQ[x] + rsum[x]);
            tM[x] = rsum[x];
            tS[x] += wt * rthem[x] * tSig[x];
        }
        if (gadget) gadget_update();
    }

    void averages(std::vector<double>& ua, std::vector<double>& ta) {
        ua.assign(uS.size(), 0.0); ta.assign(tS.size(), 0.0);
        for (GSet& S : sets) {
            if (!S.expanded) continue;
            const size_t A = S.acts.size();
            double tot = 0;
            for (size_t a = 0; a < A; a++) tot += uS[S.off + a];
            for (size_t a = 0; a < A; a++) ua[S.off + a] = tot > 0 ? uS[S.off + a] / tot : 1.0 / A;
        }
        for (GNode& g : nodes) {
            if (g.type != G_THEM || !g.expanded) continue;
            double tot = 0;
            for (int j = 0; j < g.n; j++) tot += tS[g.set + j];
            for (int j = 0; j < g.n; j++) ta[g.set + j] = tot > 0 ? tS[g.set + j] / tot : 1.0 / g.n;
        }
    }

    // ---- growth ----
    int sample(const double* p, int n, double explore) {
        std::uniform_real_distribution<double> U(0.0, 1.0);
        if (explore > 0 && U(rng) < explore) return std::uniform_int_distribution<int>(0, n - 1)(rng);
        double x = U(rng), acc = 0;
        for (int j = 0; j < n; j++) { acc += p[j]; if (x < acc) return j; }
        return n - 1;
    }

    static void welford(double& c, double& mu, double& m2, double x) {
        c += 1; const double d = x - mu; mu += d / c; m2 += d * (x - mu);
    }
    void grow_stats_us(int s) {
        const GSet& S = sets[s];
        const size_t A = S.acts.size();
        if (uAN.size() < uQ.size()) {
            uAN.resize(uQ.size(), 0.0); uAC.resize(uQ.size(), 2.0); uAmu.resize(uQ.size(), 0.0); uAM2.resize(uQ.size(), 2.0);
        }
        if (sN.size() < sets.size()) sN.resize(sets.size(), 0.0);
        (void)A;
    }
    // Obscuro exploring-player choice at our set s (its statistics are updated)
    int pick_us(int s) {
        grow_stats_us(s);
        const GSet& S = sets[s];
        const int A = (int)S.acts.size(), off = S.off;
        std::vector<double> u(A, 0.0);
        double den = 0; int cnt = 0;
        for (int h : S.hists) {
            const GNode& g = nodes[h];
            if (!g.expanded || (size_t)h >= new_from) continue;
            den += g.rc; cnt++;
            for (int a = 0; a < A; a++) u[a] += g.rc * nodes[g.first + a].v;
        }
        if (den <= 0) {                          // no reach yet: plain mean over expanded histories
            std::fill(u.begin(), u.end(), 0.0); cnt = 0;
            for (int h : S.hists) {
                const GNode& g = nodes[h];
                if (!g.expanded || (size_t)h >= new_from) continue;
                cnt++;
                for (int a = 0; a < A; a++) u[a] += nodes[g.first + a].v;
            }
            den = cnt;
        }
        if (den <= 0) return sample(&uSig[off], A, 0.0);
        for (int a = 0; a < A; a++) {
            const double x = 2.0 * u[a] / den - 1.0;
            welford(uAC[off + a], uAmu[off + a], uAM2[off + a], x);
            u[a] = x;
        }
        int pick;
        std::uniform_real_distribution<double> U(0.0, 1.0);
        if (U(rng) < 0.5) {
            std::vector<int> sup;
            for (int a = 0; a < A; a++) if (uSig[off + a] > 1e-12) sup.push_back(a);
            pick = sup.empty() ? std::uniform_int_distribution<int>(0, A - 1)(rng)
                               : sup[std::uniform_int_distribution<int>(0, (int)sup.size() - 1)(rng)];
        } else {
            const double sq = std::sqrt(sN[s]);
            double best = -1e300; pick = 0;
            for (int a = 0; a < A; a++) {
                const double q = u[a] + (uAM2[off + a] / uAC[off + a]) * sq / (1.0 + uAN[off + a]);
                if (q > best) { best = q; pick = a; }
            }
        }
        sN[s] += 1; uAN[off + pick] += 1;
        return pick;
    }
    // Obscuro exploring-player choice at their node k (they minimise our value)
    int pick_them(int k) {
        const GNode& g = nodes[k];
        const int n = g.n, off = g.set;
        if (tAN.size() < tQ.size()) {
            tAN.resize(tQ.size(), 0.0); tAC.resize(tQ.size(), 2.0); tAmu.resize(tQ.size(), 0.0); tAM2.resize(tQ.size(), 2.0);
            tN.resize(tQ.size(), 0.0);
        }
        std::vector<double> u(n);
        for (int j = 0; j < n; j++) {
            const double x = 1.0 - 2.0 * nodes[g.first + j].v;     // their utility in [-1, 1]
            welford(tAC[off + j], tAmu[off + j], tAM2[off + j], x);
            u[j] = x;
        }
        int pick;
        std::uniform_real_distribution<double> U(0.0, 1.0);
        if (U(rng) < 0.5) {
            std::vector<int> sup;
            for (int j = 0; j < n; j++) if (tSig[off + j] > 1e-12) sup.push_back(j);
            pick = sup.empty() ? std::uniform_int_distribution<int>(0, n - 1)(rng)
                               : sup[std::uniform_int_distribution<int>(0, (int)sup.size() - 1)(rng)];
        } else {
            const double sq = std::sqrt(tN[off]);
            double best = -1e300; pick = 0;
            for (int j = 0; j < n; j++) {
                const double q = u[j] + (tAM2[off + j] / tAC[off + j]) * sq / (1.0 + tAN[off + j]);
                if (q > best) { best = q; pick = j; }
            }
        }
        tN[off] += 1; tAN[off + pick] += 1;
        return pick;
    }
    // new decision: pure strategy on the child with the best leaf value (Obscuro §C.5)
    void pure_init_us(int s, int h) {
        const GSet& S = sets[s];
        const int A = (int)S.acts.size();
        for (int a = 0; a < A; a++) if (uQ[S.off + a] != 0) return;      // already has regrets
        int best = 0;
        for (int a = 1; a < A; a++) if (nodes[nodes[h].first + a].leaf > nodes[nodes[h].first + best].leaf) best = a;
        uQ[S.off + best] = 1e-9;
        for (int a = 0; a < A; a++) uSig[S.off + a] = a == best ? 1.0 : 0.0;
    }
    void pure_init_them(int k) {
        const GNode& g = nodes[k];
        for (int j = 0; j < g.n; j++) if (tQ[g.set + j] != 0) return;     // set already has regrets
        int best = 0;
        for (int j = 1; j < g.n; j++) if (nodes[g.first + j].leaf < nodes[g.first + best].leaf) best = j;
        tQ[g.set + best] = 1e-9;
        for (int j = 0; j < g.n; j++) tSig[g.set + j] = j == best ? 1.0 : 0.0;
    }

    // one simulation from a root board; returns whether anything was expanded
    bool simulate(const std::vector<int>& roots, const std::vector<double>& cum, int explorer) {
        std::uniform_real_distribution<double> U(0.0, cum.back());
        const double x = U(rng);
        int h = roots[std::upper_bound(cum.begin(), cum.end(), x) - cum.begin()];
        for (int guard = 0; guard < 200; guard++) {
            GNode& g = nodes[h];
            if (g.type != G_US || g.set < 0) return false;
            if (explore_mode == 1 && (size_t)h >= new_from) return false;     // "New": CFR has not seen it
            GSet& S = sets[g.set];
            if (hist_level && !g.expanded) {
                std::vector<Move> legal;
                gen_moves(g.w, ~0ULL, ~0ULL, legal);
                if ((double)legal.size() * per_leaf() > left()) return false;
                const World w = g.w;
                const int s0 = g.set;
                const bool fresh = !sets[s0].expanded;
                init_set(s0, w);
                if (!sets[s0].expanded) return false;
                expand_hist(h);
                if (explore_mode == 1 && fresh) pure_init_us(s0, h);
                return true;
            }
            if (!S.expanded) {
                // cost: every history x every move; skip sets that do not fit in the time left
                std::vector<Move> legal;
                gen_moves(g.w, ~0ULL, ~0ULL, legal);
                if (S.too_big || (double)S.hists.size() * legal.size() * per_leaf() > 0.5 * left()) {
                    S.too_big = true; skipped++;
                    return false;
                }
                expand_set(g.set);
                return S.expanded;
            }
            if (!g.expanded) { expand_hist(h); return true; }
            // root: every candidate gets the same share of growth (round robin), so the
            // candidates are compared at similar depth; below the root, the strategies
            int a;
            if (explore_mode == 1) a = explorer == G_US ? pick_us(nodes[h].set) : sample(&uSig[sets[nodes[h].set].off], (int)sets[nodes[h].set].acts.size(), 0.0);
            else a = S.parent < 0 ? (int)(root_rr++ % (long long)S.acts.size())
                                  : sample(&uSig[S.off], (int)S.acts.size(), explorer == G_US ? eps : 0.0);
            int k = nodes[h].first + a;
            if (nodes[k].type != G_THEM) return false;
            if (explore_mode == 1 && (size_t)k >= new_from) return false;
            if (!nodes[k].expanded) {
                // their replies (~30 leaves) plus histories joining expanded sets
                if (40.0 * per_leaf() > left()) return false;
                expand_them(k);
                if (explore_mode == 1 && nodes[k].expanded) pure_init_them(k);
                return nodes[k].expanded;
            }
            int r = explore_mode == 1 ? (explorer == G_THEM ? pick_them(k) : sample(&tSig[nodes[k].set], nodes[k].n, 0.0))
                                      : sample(&tSig[nodes[k].set], nodes[k].n, explorer == G_THEM ? eps : 0.0);
            h = nodes[k].first + r;
        }
        return false;
    }

    // Value (our view) of node i when WE best-respond to their strategy `ta` (our sets choose the
    // action maximising the their-reach-weighted value over the set's expanded histories) —
    // needs forward() with `ta` first (node rc). For the Nash gap on the grown tree.
    std::vector<double> brv;
    std::vector<int> brs;
    double br_us_value(int i, const double* ta) {
        if (!std::isnan(brv[i])) return brv[i];
        const GNode& g = nodes[i];
        double v;
        if (!g.expanded || g.type == G_TERM) v = g.leaf;
        else if (g.type == G_THEM) {
            v = 0;
            for (int j = 0; j < g.n; j++) v += ta[g.set + j] * br_us_value(g.first + j, ta);
        } else {
            const int s = g.set;
            if (brs[s] < 0) {
                const GSet& S = sets[s];
                int best = 0; double bv = -1e300;
                for (size_t a = 0; a < S.acts.size(); a++) {
                    double x = 0;
                    for (int h : S.hists) if (nodes[h].expanded) x += nodes[h].rc * br_us_value(nodes[h].first + (int)a, ta);
                    if (x > bv) { bv = x; best = (int)a; }
                }
                brs[s] = best;
            }
            v = br_us_value(g.first + brs[s], ta);
        }
        brv[i] = v;
        return v;
    }

    // Their best response at the information-set level when we commit to root move `ra`
    // (our strategy `ua` below the root): per-board values for the move choice in opp-sets mode.
    // ruX = our reach below the root (root move excluded), rmove = root move of each node.
    std::vector<double> ruX, tbv;
    std::vector<int> rmove, tbr;
    int cur_ra = -1;
    void prep_br_them(const double* ua) {
        ruX.assign(nodes.size(), 0.0); rmove.assign(nodes.size(), -1);
        for (size_t i = 0; i < nodes.size(); i++) {
            const GNode& g = nodes[i];
            if (g.parent < 0) { ruX[i] = 1.0; }
            if (!g.expanded) continue;
            for (int j = 0; j < g.n; j++) {
                const int c = g.first + j;
                if (g.type == G_US) {
                    const bool root = sets[g.set].parent < 0;
                    ruX[c] = root ? ruX[i] : ruX[i] * ua[sets[g.set].off + j];
                    rmove[c] = root ? j : rmove[i];
                } else { ruX[c] = ruX[i]; rmove[c] = rmove[i]; }
            }
        }
    }
    double br_them_value(int i, const double* ua) {
        if (!std::isnan(tbv[i])) return tbv[i];
        const GNode& g = nodes[i];
        double v;
        if (!g.expanded || g.type == G_TERM) v = g.leaf;
        else if (g.type == G_US) {
            v = 0;
            const double* s = ua + sets[g.set].off;
            for (int j = 0; j < g.n; j++) if (s[j] > 0) v += s[j] * br_them_value(g.first + j, ua);
        } else if (g.ts < 0) {
            v = 1e18;
            for (int j = 0; j < g.n; j++) v = std::min(v, br_them_value(g.first + j, ua));
        } else {
            if (tbr[g.ts] < 0) {
                const TSet& T = tsets[g.ts];
                int best = 0; double bv = 1e300;
                for (int j = 0; j < g.n; j++) {
                    double x = 0;
                    for (int k : T.nodes) {
                        if (!nodes[k].expanded || rmove[k] != cur_ra) continue;
                        const double wgt = nodes[k].chance * ruX[k];
                        if (wgt > 0) x += wgt * br_them_value(nodes[k].first + j, ua);
                    }
                    if (x < bv) { bv = x; best = j; }
                }
                tbr[g.ts] = best;
            }
            v = br_them_value(g.first + tbr[g.ts], ua);
        }
        tbv[i] = v;
        return v;
    }

    int depth_of(int i) const {
        int d = 0;
        while (nodes[i].parent >= 0) { i = nodes[i].parent; d++; }
        return d;
    }
};

// ===================== end GT-CFR =====================
