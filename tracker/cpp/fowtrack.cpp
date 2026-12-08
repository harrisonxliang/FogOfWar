// fowtrack — compiled core of the exact FoW world tracker (P2).
//
// Mirrors tracker/tracker.py (ExactTracker) step for step; the Python file is
// the readable specification and test_cpp_tracker.py checks the two produce
// IDENTICAL world sets on replays. Rules follow referee.py / python-chess 1.11
// exactly (FowBoard: pseudo-legal moves, castling without attack tests,
// python-chess push() semantics for castling rights and en passant).
//
// S never leaves C++: Python reads individual worlds by index (the planner
// only samples ~8 per turn), so we never pay python-chess object costs for
// the whole set.
//
// C ABI for ctypes (no pybind11/pyo3: the arena builds offline with g++ 12).
// C++17 only.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>  // std::abs(int) — the search kernel's centrality term
#include <cstring>
#include <deque>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

using u64 = uint64_t;

namespace {

enum { PAWN = 0, KNIGHT, BISHOP, ROOK, QUEEN, KING };  // = python piece_type - 1
constexpr int WHITE = 1, BLACK = 0;                    // = python chess.WHITE/BLACK

constexpr u64 RANK1 = 0xFFULL, RANK8 = 0xFFULL << 56;
constexpr u64 bit(int s) { return 1ULL << s; }
inline int lsb(u64 b) { return __builtin_ctzll(b); }
inline int popcnt(u64 b) { return __builtin_popcountll(b); }
inline int rank_of(int s) { return s >> 3; }
inline int file_of(int s) { return s & 7; }
inline int sq(int f, int r) { return r * 8 + f; }

u64 KNIGHT_ATT[64], KING_ATT[64], PAWN_ATT[2][64];
u64 RANK_MASK[8];

struct Tables {
    Tables() {
        for (int r = 0; r < 8; r++) RANK_MASK[r] = 0xFFULL << (8 * r);
        for (int s = 0; s < 64; s++) {
            int f = file_of(s), r = rank_of(s);
            static const int kn[8][2] = {{1,2},{2,1},{2,-1},{1,-2},{-1,-2},{-2,-1},{-2,1},{-1,2}};
            static const int kg[8][2] = {{1,0},{1,1},{0,1},{-1,1},{-1,0},{-1,-1},{0,-1},{1,-1}};
            for (auto& d : kn) { int nf=f+d[0], nr=r+d[1]; if (nf>=0&&nf<8&&nr>=0&&nr<8) KNIGHT_ATT[s] |= bit(sq(nf,nr)); }
            for (auto& d : kg) { int nf=f+d[0], nr=r+d[1]; if (nf>=0&&nf<8&&nr>=0&&nr<8) KING_ATT[s] |= bit(sq(nf,nr)); }
            // PAWN_ATT[color][s]: squares a pawn of `color` on s attacks
            for (int df : {-1, 1}) {
                int nf = f + df;
                if (nf < 0 || nf > 7) continue;
                if (r < 7) PAWN_ATT[WHITE][s] |= bit(sq(nf, r + 1));
                if (r > 0) PAWN_ATT[BLACK][s] |= bit(sq(nf, r - 1));
            }
        }
    }
} tables_init;

const int DIAG_DIRS[4][2] = {{1,1},{1,-1},{-1,1},{-1,-1}};
const int ORTHO_DIRS[4][2] = {{1,0},{-1,0},{0,1},{0,-1}};

inline u64 rays(int s, u64 occ, const int dirs[4][2]) {
    u64 out = 0;
    int f0 = file_of(s), r0 = rank_of(s);
    for (int d = 0; d < 4; d++) {
        int f = f0 + dirs[d][0], r = r0 + dirs[d][1];
        while (f >= 0 && f < 8 && r >= 0 && r < 8) {
            u64 b = bit(sq(f, r));
            out |= b;
            if (occ & b) break;
            f += dirs[d][0];
            r += dirs[d][1];
        }
    }
    return out;
}
inline u64 diag_att(int s, u64 occ) { return rays(s, occ, DIAG_DIRS); }
inline u64 ortho_att(int s, u64 occ) { return rays(s, occ, ORTHO_DIRS); }

// One world: full board. Field layout matches python-chess attributes.
struct World {
    u64 bb[6];        // by piece type, both colors
    u64 occ[2];       // [BLACK], [WHITE]
    u64 castling;     // python-chess castling_rights (rook-square mask)
    int8_t ep;        // python-chess ep_square, -1 = None
    uint8_t turn;     // 1 = white to move
    uint8_t pad[6];
    bool operator==(const World& o) const {
        return std::memcmp(this, &o, sizeof(World)) == 0;
    }
};
static_assert(sizeof(World) == 80, "World layout");

struct WorldHash {
    size_t operator()(const World& w) const {
        u64 h = 0x9E3779B97F4A7C15ULL;
        auto mix = [&](u64 x) {
            x += 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
            x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
            x ^= x >> 27; x *= 0x94D049BB133111EBULL;
            x ^= x >> 31;
            h ^= x;
        };
        for (int i = 0; i < 6; i++) mix(w.bb[i]);
        mix(w.occ[0]); mix(w.occ[1]); mix(w.castling);
        mix((u64)(uint8_t)w.ep | ((u64)w.turn << 8));
        return (size_t)h;
    }
};

inline int type_at(const World& w, int s) {
    u64 b = bit(s);
    if (!((w.occ[0] | w.occ[1]) & b)) return -1;
    for (int t = 0; t < 6; t++) if (w.bb[t] & b) return t;
    return -1;
}

inline void remove_at(World& w, int s) {
    u64 m = ~bit(s);
    for (int t = 0; t < 6; t++) w.bb[t] &= m;
    w.occ[0] &= m; w.occ[1] &= m;
}
inline void set_at(World& w, int s, int t, int color) {
    remove_at(w, s);
    w.bb[t] |= bit(s);
    w.occ[color] |= bit(s);
}

// python-chess clean_castling_rights() (standard chess, kings never promoted).
inline u64 clean_castling(const World& w) {
    u64 c = w.castling & w.bb[ROOK];
    u64 wc = c & RANK1 & w.occ[WHITE] & (bit(0) | bit(7));
    u64 bc = c & RANK8 & w.occ[BLACK] & (bit(56) | bit(63));
    if (!(w.occ[WHITE] & w.bb[KING] & bit(4))) wc = 0;
    if (!(w.occ[BLACK] & w.bb[KING] & bit(60))) bc = 0;
    return wc | bc;
}

struct Move { int8_t from, to, promo; };  // promo: piece index or -1

// FowBoard.generate_pseudo_legal_moves(from_mask, to_mask)
void gen_moves(const World& w, u64 from_mask, u64 to_mask, std::vector<Move>& out) {
    out.clear();
    const int c = w.turn;
    const u64 own = w.occ[c], opp = w.occ[!c], occ = own | opp;
    auto add_targets = [&](int from, u64 targets) {
        while (targets) { int to = lsb(targets); targets &= targets - 1; out.push_back({(int8_t)from, (int8_t)to, -1}); }
    };
    for (u64 b = w.bb[KNIGHT] & own & from_mask; b; b &= b - 1) { int s = lsb(b); add_targets(s, KNIGHT_ATT[s] & ~own & to_mask); }
    for (u64 b = w.bb[BISHOP] & own & from_mask; b; b &= b - 1) { int s = lsb(b); add_targets(s, diag_att(s, occ) & ~own & to_mask); }
    for (u64 b = w.bb[ROOK] & own & from_mask; b; b &= b - 1) { int s = lsb(b); add_targets(s, ortho_att(s, occ) & ~own & to_mask); }
    for (u64 b = w.bb[QUEEN] & own & from_mask; b; b &= b - 1) { int s = lsb(b); add_targets(s, (diag_att(s, occ) | ortho_att(s, occ)) & ~own & to_mask); }
    for (u64 b = w.bb[KING] & own & from_mask; b; b &= b - 1) { int s = lsb(b); add_targets(s, KING_ATT[s] & ~own & to_mask); }

    // Castling (referee.FowBoard.generate_castling_moves): no attack tests.
    {
        int rank = c == WHITE ? 0 : 7;
        int king = sq(4, rank);
        if ((from_mask & bit(king)) && (w.bb[KING] & own & bit(king))) {
            u64 rights = clean_castling(w);
            struct Side { int rook_file, target_file; int empties[3]; int n; };
            static const Side sides[2] = {{7, 6, {5, 6, 0}, 2}, {0, 2, {1, 2, 3}, 3}};
            for (const Side& sd : sides) {
                int rook = sq(sd.rook_file, rank), target = sq(sd.target_file, rank);
                if (!((rights & bit(rook)) && (to_mask & bit(target)))) continue;
                if (!(w.bb[ROOK] & own & bit(rook))) continue;
                bool blocked = false;
                for (int i = 0; i < sd.n; i++) if (occ & bit(sq(sd.empties[i], rank))) blocked = true;
                if (blocked) continue;
                out.push_back({(int8_t)king, (int8_t)target, -1});
            }
        }
    }

    // Pawns
    const u64 pawns = w.bb[PAWN] & own & from_mask;
    const int fwd = c == WHITE ? 8 : -8;
    const int start_rank = c == WHITE ? 1 : 6, promo_rank = c == WHITE ? 7 : 0;
    auto add_pawn = [&](int from, int to) {
        if (rank_of(to) == promo_rank) {
            for (int p : {QUEEN, ROOK, BISHOP, KNIGHT}) out.push_back({(int8_t)from, (int8_t)to, (int8_t)p});
        } else {
            out.push_back({(int8_t)from, (int8_t)to, -1});
        }
    };
    for (u64 b = pawns; b; b &= b - 1) {
        int s = lsb(b);
        for (u64 t = PAWN_ATT[c][s] & opp & to_mask; t; t &= t - 1) add_pawn(s, lsb(t));
        int one = s + fwd;
        if (one >= 0 && one < 64 && !(occ & bit(one))) {
            if (to_mask & bit(one)) add_pawn(s, one);
            int two = one + fwd;
            if (rank_of(s) == start_rank && !(occ & bit(two)) && (to_mask & bit(two)))
                out.push_back({(int8_t)s, (int8_t)two, -1});
        }
    }
    // En passant (python-chess generate_pseudo_legal_ep; `not ep_square` treats 0 as None)
    if (w.ep > 0 && (to_mask & bit(w.ep)) && !(occ & bit(w.ep))) {
        u64 capturers = pawns & PAWN_ATT[!c][w.ep] & RANK_MASK[c == WHITE ? 4 : 3];
        for (; capturers; capturers &= capturers - 1) out.push_back({(int8_t)lsb(capturers), w.ep, -1});
    }
}

// python-chess Board.push (with _to_chess960 castling conversion).
void push(World& w, const Move& m) {
    const int c = w.turn;
    w.castling = clean_castling(w);  // copies have an empty stack -> rights are cleaned
    int from = m.from, to = m.to;
    // _to_chess960
    if (from == 4 && (w.bb[KING] & bit(4))) {
        if (to == 6 && !(w.bb[ROOK] & bit(6))) to = 7;
        else if (to == 2 && !(w.bb[ROOK] & bit(2))) to = 0;
    } else if (from == 60 && (w.bb[KING] & bit(60))) {
        if (to == 62 && !(w.bb[ROOK] & bit(62))) to = 63;
        else if (to == 58 && !(w.bb[ROOK] & bit(58))) to = 56;
    }
    const int old_ep = w.ep;
    w.ep = -1;
    int pt = type_at(w, from);
    remove_at(w, from);
    int captured = type_at(w, to);
    w.castling &= ~bit(to) & ~bit(from);
    if (pt == KING) {
        w.castling &= c == WHITE ? ~RANK1 : ~RANK8;
    } else if (captured == KING) {
        if (c == WHITE && rank_of(to) == 7) w.castling &= ~RANK8;
        else if (c == BLACK && rank_of(to) == 0) w.castling &= ~RANK1;
    }
    if (pt == PAWN) {
        int diff = to - from;
        if (diff == 16 && rank_of(from) == 1) w.ep = (int8_t)(from + 8);
        else if (diff == -16 && rank_of(from) == 6) w.ep = (int8_t)(from - 8);
        else if (to == old_ep && (diff == 7 || diff == 9 || diff == -7 || diff == -9) && captured < 0) {
            remove_at(w, old_ep + (c == WHITE ? -8 : 8));
        }
    }
    if (m.promo >= 0) pt = m.promo;
    bool castling = pt == KING && (w.occ[c] & bit(to));
    if (castling) {
        bool a_side = file_of(to) < file_of(from);
        int rank = c == WHITE ? 0 : 7;
        remove_at(w, to);
        if (a_side) { set_at(w, sq(2, rank), KING, c); set_at(w, sq(3, rank), ROOK, c); }
        else        { set_at(w, sq(6, rank), KING, c); set_at(w, sq(5, rank), ROOK, c); }
    } else {
        set_at(w, to, pt, c);
    }
    w.turn = !w.turn;
}

// referee.observation's visible-square mask for `side` (fastvision.vision).
u64 vision(const World& w, int side) {
    const u64 ours = w.occ[side], theirs = w.occ[!side], occ = ours | theirs;
    u64 v = ours;
    for (u64 b = w.bb[KNIGHT] & ours; b; b &= b - 1) v |= KNIGHT_ATT[lsb(b)];
    for (u64 b = w.bb[KING] & ours; b; b &= b - 1) v |= KING_ATT[lsb(b)];
    for (u64 b = (w.bb[BISHOP] | w.bb[QUEEN]) & ours; b; b &= b - 1) v |= diag_att(lsb(b), occ);
    for (u64 b = (w.bb[ROOK] | w.bb[QUEEN]) & ours; b; b &= b - 1) v |= ortho_att(lsb(b), occ);
    const u64 pawns = w.bb[PAWN] & ours;
    for (u64 b = pawns; b; b &= b - 1) {
        int s = lsb(b);
        v |= PAWN_ATT[side][s] & theirs;
        int one = s + (side == WHITE ? 8 : -8);
        if (one >= 0 && one < 64 && !(occ & bit(one))) {
            v |= bit(one);
            int two = one + (side == WHITE ? 8 : -8);
            if (rank_of(s) == (side == WHITE ? 1 : 6) && !(occ & bit(two))) v |= bit(two);
        }
    }
    // En passant only when it is our turn (referee drops ep_square otherwise).
    if (w.turn == side && w.ep > 0 && !(occ & bit(w.ep))) {
        if (pawns & PAWN_ATT[!side][w.ep] & RANK_MASK[side == WHITE ? 4 : 3])
            v |= bit(w.ep) | bit(w.ep + (side == WHITE ? -8 : 8));
    }
    return v;
}

bool attacked_by(const World& w, int s, int by) {
    const u64 att = w.occ[by], occ = w.occ[0] | w.occ[1];
    if (KNIGHT_ATT[s] & w.bb[KNIGHT] & att) return true;
    if (KING_ATT[s] & w.bb[KING] & att) return true;
    if (PAWN_ATT[!by][s] & w.bb[PAWN] & att) return true;
    if (diag_att(s, occ) & (w.bb[BISHOP] | w.bb[QUEEN]) & att) return true;
    if (ortho_att(s, occ) & (w.bb[ROOK] | w.bb[QUEEN]) & att) return true;
    return false;
}

struct Obs {
    u64 visible = 0, empty = 0, ours = 0, their_any = 0, their_type[6] = {0, 0, 0, 0, 0, 0};
    bool parse(const char* s, int side) {
        for (int i = 0; i < 64; i++) {
            char ch = s[i];
            if (ch == '?') continue;
            u64 b = bit(i);
            visible |= b;
            if (ch == '-') { empty |= b; continue; }
            bool upper = ch >= 'A' && ch <= 'Z';
            char lo = upper ? (char)(ch - 'A' + 'a') : ch;
            int t;
            switch (lo) {
                case 'p': t = PAWN; break; case 'n': t = KNIGHT; break; case 'b': t = BISHOP; break;
                case 'r': t = ROOK; break; case 'q': t = QUEEN; break; case 'k': t = KING; break;
                default: return false;
            }
            if ((int)upper == side) ours |= b;
            else { their_type[t] |= b; their_any |= b; }
        }
        return true;
    }
};

using Clock = std::chrono::steady_clock;

struct Tracker {
    int side;
    long long cap = 5000;
    std::mt19937_64 rng;
    std::vector<World> worlds;
    bool expect_expand = false;
    std::string prev_obs;
    std::vector<std::string> history;  // "o<64 chars>" | "m<from>,<to>,<promo>"
    long long stat_capped = 0, stat_truncated = 0, stat_candidates = 0;
    std::vector<Move> moves;  // scratch
    // Belief prior for likelihood-ordered capping (ft_set_prior). Per ORIGINAL
    // square: log P(empty-of-enemy), log P(enemy P..K) — the capmark model's
    // marginals for the CURRENT view. Without it, capping is uniform random.
    // Diagnosis (Dec 3): every time the true board left S (48/48 in 92 v4+
    // games, 28 games affected, median ply 50) it was cut by the uniform cap;
    // at |S| = cap the truth survived only 37% of decisions.
    bool has_prior = false;
    double prior[64][7];
    double keep_top = 0.7;  // share of the cap filled by top-scored worlds; rest uniform
    // Parked worlds (Dec 7, P3). Every cap cut throws consistent worlds away for
    // ever; in v14's 18 arena losses the true world was gone at 8 losing
    // decisions, 4 with the live set collapsed to 1-3 wrong boards. The cut's
    // tail is parked at its history position and advanced through later
    // events with the update budget's leftover; a group that catches up rejoins
    // S (deduplicated) when the live set has room. ft_set_park(0) = off.
    struct Group { std::vector<World> v; size_t pos; bool exp; };
    std::deque<Group> parked;
    long long park_cap = 0;
    bool parking_blocked = false;  // while advancing parked groups or rebuilding
    long long stat_park_groups = 0, stat_park_merged = 0, stat_park_dropped = 0, stat_park_recovered = 0;

    double prior_score(const World& w, u64 unseen) const {
        const u64 theirs = w.occ[!side];
        double s = 0.0;
        for (u64 b = unseen; b; b &= b - 1) s += prior[lsb(b)][0];
        for (int t = 0; t < 6; t++)
            for (u64 b = w.bb[t] & theirs & unseen; b; b &= b - 1) {
                const int q = lsb(b);
                s += prior[q][t + 1] - prior[q][0];
            }
        return s;
    }

    // Reorder v so the highest-prior worlds come first (stable for ties).
    void order_by_prior(std::vector<World>& v, u64 unseen) const {
        std::vector<std::pair<double, size_t>> sc(v.size());
        for (size_t i = 0; i < v.size(); i++) sc[i] = {-prior_score(v[i], unseen), i};
        std::stable_sort(sc.begin(), sc.end());
        std::vector<World> out;
        out.reserve(v.size());
        for (auto& p : sc) out.push_back(v[p.second]);
        v.swap(out);
    }

    Tracker(int side_, u64 seed) : side(side_), rng(seed) { worlds.push_back(start_position()); }

    static World start_position() {
        World w{};
        w.bb[PAWN] = 0x00FF00000000FF00ULL;
        w.bb[KNIGHT] = bit(1) | bit(6) | bit(57) | bit(62);
        w.bb[BISHOP] = bit(2) | bit(5) | bit(58) | bit(61);
        w.bb[ROOK] = bit(0) | bit(7) | bit(56) | bit(63);
        w.bb[QUEEN] = bit(3) | bit(59);
        w.bb[KING] = bit(4) | bit(60);
        w.occ[WHITE] = 0xFFFFULL;
        w.occ[BLACK] = 0xFFFFULL << 48;
        w.castling = bit(0) | bit(7) | bit(56) | bit(63);
        w.ep = -1;
        w.turn = WHITE;
        return w;
    }

    bool content_ok(const Obs& m, const World& w) const {
        const u64 theirs = w.occ[!side];
        if (theirs & m.empty) return false;
        if (w.occ[side] != m.ours) return false;
        for (int t = 0; t < 6; t++)
            if ((w.bb[t] & theirs & m.visible) != m.their_type[t]) return false;
        return true;
    }

    // Park the tail v[limit..) of a cut (the live set keeps v[0, limit)).
    void park_tail(std::vector<World>& v, long long limit) {
        if (park_cap <= 0 || parking_blocked || (long long)v.size() <= limit) return;
        Group g; g.pos = history.size(); g.exp = true;
        const long long tail = (long long)v.size() - limit;
        if (tail <= park_cap) {
            g.v.assign(v.begin() + limit, v.end());
        } else {
            // the tail's head is the next-most-likely under the prior (when one
            // was set); keep half of it and a uniform sample of the rest
            const long long head = park_cap / 2;
            g.v.assign(v.begin() + limit, v.begin() + limit + head);
            std::vector<World> rest(v.begin() + limit + head, v.end());
            const long long want = park_cap - head;
            for (long long i = 0; i < want; i++) {
                std::uniform_int_distribution<long long> d(i, (long long)rest.size() - 1);
                std::swap(rest[i], rest[d(rng)]);
            }
            g.v.insert(g.v.end(), rest.begin(), rest.begin() + want);
        }
        parked.push_back(std::move(g));
        stat_park_groups++;
        while (parked.size() > 2) { parked.pop_front(); stat_park_dropped++; }
    }

    void cap_in_place(std::vector<World>& v, long long limit, u64 unseen = 0) {
        if (limit <= 0 || (long long)v.size() <= limit) return;
        stat_capped++;
        if (has_prior && unseen) {
            // Likelihood-ordered cap: the top keep_top*limit worlds by prior
            // score, then a uniform sample of the remainder (robust when the
            // model is confidently wrong). Result is ordered best-first, so a
            // time-truncated expansion next ply reaches likely parents first.
            order_by_prior(v, unseen);
            long long top = std::max(1LL, (long long)(keep_top * (double)limit));
            for (long long i = top; i < limit; i++) {
                std::uniform_int_distribution<long long> d(i, (long long)v.size() - 1);
                std::swap(v[i], v[d(rng)]);
            }
            park_tail(v, limit);
            v.resize(limit);
            return;
        }
        for (long long i = 0; i < limit; i++) {
            std::uniform_int_distribution<long long> d(i, (long long)v.size() - 1);
            std::swap(v[i], v[d(rng)]);
        }
        park_tail(v, limit);
        v.resize(limit);
    }

    // Advance parked groups through the history they have not seen yet, within
    // the deadline; merge a caught-up group when the live set has room.
    void advance_parked(Clock::time_point deadline) {
        if (parked.empty() || park_cap <= 0) return;
        parking_blocked = true;
        while (!parked.empty() && Clock::now() < deadline) {
            Group& g = parked.front();
            if (g.pos >= history.size()) {
                if ((long long)(worlds.size() + g.v.size()) <= cap || (long long)worlds.size() < cap / 2) {
                    std::unordered_set<World, WorldHash> seen(worlds.begin(), worlds.end());
                    long long added = 0;
                    for (const World& w : g.v)
                        if (seen.insert(w).second) { worlds.push_back(w); added++; }
                    stat_park_recovered += added;
                    stat_park_merged++;
                    if ((long long)worlds.size() > cap) cap_in_place(worlds, cap, 0);  // blocked: plain cut
                    parked.pop_front();
                    continue;
                }
                break;  // live set is healthy and full: keep the group as insurance
            }
            if (history.size() - g.pos > 16) { parked.pop_front(); stat_park_dropped++; continue; }
            const std::string& ev = history[g.pos];
            if (ev[0] == 'm') {
                int f, t, pr;
                std::sscanf(ev.c_str() + 1, "%d,%d,%d", &f, &t, &pr);
                apply_ours(g.v, Move{(int8_t)f, (int8_t)t, (int8_t)pr});
                g.exp = false;
            } else {
                Obs m;
                m.parse(ev.c_str() + 1, side);
                if (!g.exp) { g.v = filter(g.v, m); g.exp = true; }
                else {
                    const double left = std::chrono::duration<double>(deadline - Clock::now()).count();
                    if (left <= 0.0) break;
                    g.v = expand(g.v, m, left, park_cap);
                    g.exp = true;
                }
            }
            g.pos++;
            if (g.v.empty()) { parked.pop_front(); stat_park_dropped++; }
        }
        parking_blocked = false;
    }

    std::vector<World> filter(const std::vector<World>& in, const Obs& m) {
        std::vector<World> out;
        out.reserve(in.size());
        for (const World& w : in)
            if (content_ok(m, w) && vision(w, side) == m.visible) out.push_back(w);
        return out;
    }

    std::vector<World> expand(const std::vector<World>& in, const Obs& m, double budget_s, long long limit) {
        std::vector<World> out;
        if (in.empty()) return out;
        const int them = !side;
        const u64 base_ours = in[0].occ[side];
        const u64 lost = base_ours & ~m.ours;
        if ((m.ours & ~base_ours) || popcnt(lost) > 1) return out;
        int lost_sq = lost ? lsb(lost) : -1;
        u64 to_mask;
        if (lost_sq >= 0) {
            int ep_target = side == WHITE ? lost_sq - 8 : lost_sq + 8;
            to_mask = bit(lost_sq) | ((ep_target >= 0 && ep_target < 64) ? bit(ep_target) : 0);
        } else {
            to_mask = ~m.empty & ~base_ours;
        }
        const int home = them == WHITE ? 0 : 7;
        const u64 rook_homes = bit(sq(0, home)) | bit(sq(7, home));
        const u64 rook_castle_targets = bit(sq(3, home)) | bit(sq(5, home));
        const u64 king_castle_targets = bit(sq(2, home)) | bit(sq(6, home));

        std::vector<size_t> order(in.size());
        for (size_t i = 0; i < order.size(); i++) order[i] = i;
        const bool timed = budget_s > 0;
        if (timed && has_prior) {
            // Time-truncated expansion reaches the likeliest parents first
            // (scored against the new view's unseen squares — a close proxy:
            // only the opponent's one moved piece differs).
            std::vector<std::pair<double, size_t>> sc(in.size());
            for (size_t i = 0; i < in.size(); i++) sc[i] = {-prior_score(in[i], ~m.visible), i};
            std::stable_sort(sc.begin(), sc.end());
            for (size_t i = 0; i < order.size(); i++) order[i] = sc[i].second;
        } else if (timed) {
            std::shuffle(order.begin(), order.end(), rng);
        }
        const auto deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(timed ? budget_s : 0));

        std::unordered_set<World, WorldHash> seen;
        seen.reserve(in.size() * 4 + 16);
        for (size_t count = 0; count < order.size(); count++) {
            if (timed && (count & 63) == 0 && Clock::now() > deadline) { stat_truncated++; break; }
            const World& w = in[order[count]];
            const u64 theirs = w.occ[them];
            u64 vacated = 0, appear = 0;
            for (int t = 0; t < 6; t++) {
                u64 mine = w.bb[t] & theirs;
                vacated |= mine & m.visible & ~m.their_type[t];
                appear |= m.their_type[t] & ~mine;
            }
            u64 from_mask = ~0ULL;
            if (vacated) {
                from_mask = vacated;
                if (vacated & rook_homes) from_mask |= w.bb[KING] & theirs;
            }
            u64 local_to = to_mask;
            if (appear) local_to &= appear | ((appear & rook_castle_targets) ? king_castle_targets : 0);
            gen_moves(w, from_mask, local_to, moves);
            for (const Move& mv : moves) {
                bool is_ep = mv.to == w.ep && w.ep > 0 && (w.bb[PAWN] & bit(mv.from)) &&
                             file_of(mv.from) != file_of(mv.to) && !((w.occ[0] | w.occ[1]) & bit(mv.to));
                if (lost_sq < 0) { if (is_ep) continue; }
                else if (mv.to != lost_sq && !is_ep) continue;
                stat_candidates++;
                World child = w;
                push(child, mv);
                if (!content_ok(m, child)) continue;
                if (vision(child, side) != m.visible) continue;
                if (seen.insert(child).second) out.push_back(child);
            }
        }
        cap_in_place(out, limit, ~m.visible);
        return out;
    }

    void apply_ours(std::vector<World>& v, const Move& mv) {
        std::vector<World> out;
        out.reserve(v.size());
        for (World& w : v) {
            gen_moves(w, bit(mv.from), bit(mv.to), moves);
            bool ok = false;
            for (const Move& g : moves) if (g.from == mv.from && g.to == mv.to && g.promo == mv.promo) ok = true;
            if (!ok) continue;
            World child = w;
            push(child, mv);
            out.push_back(child);
        }
        v.swap(out);
    }

    long long update(const char* obs, double budget_s) {
        const auto t0 = Clock::now();
        Obs m;
        if (!m.parse(obs, side)) return -1;
        history.push_back(std::string("o") + std::string(obs, 64));
        if (!expect_expand) {
            worlds = filter(worlds, m);
            expect_expand = true;
        } else {
            worlds = expand(worlds, m, budget_s, cap);
        }
        cap_in_place(worlds, cap, ~m.visible);
        has_prior = false;  // a prior is valid for ONE observation only
        prev_obs.assign(obs, 64);
        if (budget_s > 0 && !parked.empty()) {
            // leftover of this update's budget (all of it when S just emptied)
            const double frac = worlds.empty() ? 1.0 : 0.8;
            advance_parked(t0 + std::chrono::duration_cast<Clock::duration>(
                std::chrono::duration<double>(budget_s * frac)));
        }
        return (long long)worlds.size();
    }

    long long record_move(int from, int to, int promo) {
        Move mv{(int8_t)from, (int8_t)to, (int8_t)promo};
        history.push_back("m" + std::to_string(from) + "," + std::to_string(to) + "," + std::to_string(promo));
        apply_ours(worlds, mv);
        expect_expand = false;
        return (long long)worlds.size();
    }

    // Replay the whole history from the start position with a beam cap.
    long long rebuild(double budget_s, long long beam) {
        parking_blocked = true;
        const auto deadline = Clock::now() + std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(budget_s));
        std::vector<World> v{start_position()};
        bool exp = false;
        for (const std::string& ev : history) {
            if (Clock::now() > deadline) { v.clear(); break; }
            if (ev[0] == 'm') {
                int f, t, p;
                std::sscanf(ev.c_str() + 1, "%d,%d,%d", &f, &t, &p);
                apply_ours(v, Move{(int8_t)f, (int8_t)t, (int8_t)p});
                exp = false;
                continue;
            }
            Obs m;
            m.parse(ev.c_str() + 1, side);
            if (!exp) { v = filter(v, m); exp = true; }
            else {
                double left = std::chrono::duration<double>(deadline - Clock::now()).count();
                v = expand(v, m, std::max(left, 1e-6), beam);
            }
            if (v.empty()) break;
        }
        if (!v.empty()) worlds.swap(v);
        else worlds.clear();
        parking_blocked = false;
        return (long long)worlds.size();
    }

    long long danger_index() const {
        for (size_t i = 0; i < worlds.size(); i++) {
            u64 king = worlds[i].bb[KING] & worlds[i].occ[side];
            if (king && attacked_by(worlds[i], lsb(king), !side)) return (long long)i;
        }
        return -1;
    }
};

void to_fields(const World& w, unsigned long long* out) {
    for (int t = 0; t < 6; t++) out[t] = w.bb[t];
    out[6] = w.occ[WHITE];
    out[7] = w.occ[BLACK];
    out[8] = w.castling;
    out[9] = w.ep < 0 ? ~0ULL : (u64)w.ep;
    out[10] = w.turn;
}

World from_fields(const unsigned long long* in) {
    World w{};
    for (int t = 0; t < 6; t++) w.bb[t] = in[t];
    w.occ[WHITE] = in[6];
    w.occ[BLACK] = in[7];
    w.castling = in[8];
    w.ep = in[9] == ~0ULL ? -1 : (int8_t)in[9];
    w.turn = (uint8_t)(in[10] ? 1 : 0);
    return w;
}

// ======================= search kernel (P3, David) =========================
// Alpha-beta + quiescence over the SAME World / gen_moves / push / vision as
// the tracker above — this section only CONSUMES the verified machinery.
// Differential-tested from Python (bot/test_cpp_search.py):
//   ft_eval(fog=1)              == boardeval.evaluator.material_eval(fog=True)
//   ft_search(use_qsearch=0)    == pure minimax with the same eval at the leaf
// FoW semantics mirror boardeval.evaluator.terminal_score exactly: no check
// rule; whoever moves next can take a hanging king; missing king = decided.

const double S_WIN = 100000.0;
const double S_PIECE[6] = {100, 300, 310, 500, 900, 0};
const double S_PAWN_RANK[8] = {0, 0, 2, 5, 10, 20, 40, 0};
const double S_RING[4] = {12, 8, 4, 0};  // centrality for N/B, center ring out
// Development terms — mirror boardeval.evaluator CENTER_PAWN_BONUS /
// UNDEVELOPED_PENALTY exactly (differential-tested).
const u64 S_CENTER = bit(27) | bit(28) | bit(35) | bit(36);  // d4 e4 d5 e5
const double S_CENTER_PAWN = 14, S_UNDEVELOPED = 18;
const double S_PASSED[8] = {0, 0, 10, 20, 35, 60, 100, 0};
// Endgame terms — mirror boardeval.evaluator exactly (differential-tested).
static bool S_ENDGAME_ON = false;  // mirror of evaluator.ENDGAME_ON (ft_set_endgame)
const double S_EG_PHASE = 1300, S_KING_CENTER = 9, S_KING_PROX = 6,
             S_ROOK_OPEN = 16, S_ROOK_CUT = 20;
inline int center_dist(int coord) { return std::min(std::abs(coord - 3), std::abs(coord - 4)); }
inline int king_center(int s) { return -(center_dist(file_of(s)) + center_dist(rank_of(s))); }
inline int chebyshev(int a, int b) {
    return std::max(std::abs(file_of(a) - file_of(b)), std::abs(rank_of(a) - rank_of(b)));
}
inline double nonpawn_material(const World& w, int c) {
    u64 occ = w.occ[c];
    return S_PIECE[KNIGHT] * popcnt(w.bb[KNIGHT] & occ)
         + S_PIECE[BISHOP] * popcnt(w.bb[BISHOP] & occ)
         + S_PIECE[ROOK] * popcnt(w.bb[ROOK] & occ)
         + S_PIECE[QUEEN] * popcnt(w.bb[QUEEN] & occ);
}
u64 S_PASSED_MASK[2][64];  // [color][sq]: own+adjacent files strictly ahead

struct STables {
    STables() {
        for (int s = 0; s < 64; s++) {
            int f = file_of(s), r = rank_of(s);
            for (int ff = f - 1; ff <= f + 1; ff++) {
                if (ff < 0 || ff > 7) continue;
                for (int rr = r + 1; rr < 8; rr++) S_PASSED_MASK[WHITE][s] |= bit(sq(ff, rr));
                for (int rr = 0; rr < r; rr++) S_PASSED_MASK[BLACK][s] |= bit(sq(ff, rr));
            }
        }
    }
} s_tables_init;
const double S_HIDDEN_ATT = 40, S_SEEN_KEY = 8, S_EXPOSURE = 12, S_QEXPOSURE = 6;  // mirror evaluator
// Piece exposure (mirror evaluator.PIECE_EXPOSURE_*): per unseen square from
// which an enemy piece could capture a N/B/R (+ the two pawn-attack squares),
// x S_PEXP_DEF if the piece is defended. S_PIECE_EXPOSURE is the runtime scale
// (ft_set_piece_exposure; configs.piece_exposure).
const double S_PEXP_N = 4.0, S_PEXP_B = 4.0, S_PEXP_R = 3.0, S_PEXP_DEF = 0.35;
static double S_PIECE_EXPOSURE = 1.0;
static double S_KQ_EXPOSURE = 1.0;   // ft_set_kq_exposure
// Dec 7 residual fit (result ~ Stockfish eval of the true board + fog features,
// 46k corpus positions of 1500+ games): cp per unit ON TOP of the engine.
static double S_QEXP_SCALE = 1.0;    // ft_set_queen_exposure: queen part of the exposure term alone
static double S_SEEN_SCALE = 1.0;    // ft_set_seen_key: fit says -33 cp per key piece inside enemy vision (we use -8)
const double S_VISION_CP = 7.0;      // fit: +7.7..8.2 cp per square of vision difference (z=12)
static double S_VISION_SCALE = 0.0;  // ft_set_vision
const double S_PAWN_FOG_CP = 60.0;   // fit: pawn worth -19 + 92 x endgame phase cp beyond Stockfish
static double S_PAWN_FOG_SCALE = 0.0;// ft_set_pawn_fog
const double S_START_NPM = 2.0 * (2 * 300 + 2 * 310 + 2 * 500 + 900);  // both sides' non-pawn material at the start
const double S_INVIS_ATT = 0.08;      // mirror evaluator.INVISIBLE_ATTACK
static double S_INVIS_SCALE = 0.0;    // ft_set_invisible_attack
static bool S_DELTA_ON = true;       // ft_set_delta: qsearch delta pruning
// mirror evaluator._exposure: unseen squares from which an enemy piece could
// attack `sq` now or next move.
inline int s_exposure(const World& w, int sq, u64 unseen, u64 them, u64 occ) {
    int e = 0;
    if (w.bb[KNIGHT] & them) e += popcnt(KNIGHT_ATT[sq] & unseen);
    if ((w.bb[ROOK] | w.bb[QUEEN]) & them) e += popcnt(ortho_att(sq, occ) & unseen);
    if ((w.bb[BISHOP] | w.bb[QUEEN]) & them) e += popcnt(diag_att(sq, occ) & unseen);
    return e;
}
const int S_QDEPTH = 12;  // quiescence safety cap

inline u64 attackers_bb(const World& w, int s, int by) {
    const u64 occ = w.occ[0] | w.occ[1], att = w.occ[by];
    return (KNIGHT_ATT[s] & w.bb[KNIGHT] & att)
         | (KING_ATT[s] & w.bb[KING] & att)
         | (PAWN_ATT[!by][s] & w.bb[PAWN] & att)
         | (diag_att(s, occ) & (w.bb[BISHOP] | w.bb[QUEEN]) & att)
         | (ortho_att(s, occ) & (w.bb[ROOK] | w.bb[QUEEN]) & att);
}

// boardeval.evaluator.terminal_score; returns true when decided.
inline bool s_terminal(const World& w, int side, double* out) {
    const u64 ok = w.bb[KING] & w.occ[side], tk = w.bb[KING] & w.occ[!side];
    if (!ok) { *out = -S_WIN; return true; }
    if (!tk) { *out = S_WIN; return true; }
    if ((int)w.turn == side && attacked_by(w, lsb(tk), side)) { *out = S_WIN; return true; }
    if ((int)w.turn != side && attacked_by(w, lsb(ok), !side)) { *out = -S_WIN; return true; }
    return false;
}

// boardeval.evaluator.material_eval, term for term.
double s_eval(const World& w, int side, bool fog) {
    double terminal;
    if (s_terminal(w, side, &terminal)) return terminal;
    double score = 0;
    for (int c = 0; c <= 1; c++) {
        const double sign = (c == side) ? 1.0 : -1.0;
        const u64 own = w.occ[c];
        const u64 enemy_pawns = w.bb[PAWN] & w.occ[!c];
        for (u64 b = w.bb[PAWN] & own; b; b &= b - 1) {
            int s = lsb(b);
            int r = c == WHITE ? rank_of(s) : 7 - rank_of(s);
            score += sign * (S_PIECE[PAWN] + S_PAWN_RANK[r]
                             + ((S_CENTER >> s) & 1 ? S_CENTER_PAWN : 0.0)
                             + ((S_PASSED_MASK[c][s] & enemy_pawns) ? 0.0 : S_PASSED[r]));
        }
        for (int pt : {KNIGHT, BISHOP}) {
            for (u64 b = w.bb[pt] & own; b; b &= b - 1) {
                int s = lsb(b);
                int ring = std::max(std::abs(2 * file_of(s) - 7),
                                    std::abs(2 * rank_of(s) - 7));  // 1,3,5,7
                score += sign * (S_PIECE[pt] + S_RING[(ring - 1) / 2]
                                 - (rank_of(s) == (c == WHITE ? 0 : 7)
                                    ? S_UNDEVELOPED : 0.0));
            }
        }
        score += sign * (S_PIECE[ROOK] * popcnt(w.bb[ROOK] & own)
                         + S_PIECE[QUEEN] * popcnt(w.bb[QUEEN] & own));
        // Shelter pawns in front of the king.
        const int king = lsb(w.bb[KING] & own);
        const int step = c == WHITE ? 1 : -1;
        const int kr = rank_of(king), kf = file_of(king);
        if (kr + step >= 0 && kr + step <= 7)
            for (int df = -1; df <= 1; df++) {
                int f = kf + df;
                if (f >= 0 && f < 8 && (w.bb[PAWN] & own & bit(sq(f, kr + step))))
                    score += sign * 12.0;
            }
    }
    const int our_king = lsb(w.bb[KING] & w.occ[side]);
    const int their_king = lsb(w.bb[KING] & w.occ[!side]);
    score -= 25.0 * popcnt(attackers_bb(w, our_king, !side));
    score += 25.0 * popcnt(attackers_bb(w, their_king, side));
    // Endgame: king activity + rook activity, weighted by how far into the
    // endgame we are (mirror boardeval.evaluator.endgame_terms). Cheap gate
    // first (v7.1): if BOTH sides still have >= S_EG_PHASE non-pawn material
    // the phase factor is 0 for both colors, so skip the whole block — it was
    // costing 2x eval time (4.3->2.0 Mnode/s) at every middlegame leaf.
    const double np_w = nonpawn_material(w, WHITE), np_b = nonpawn_material(w, BLACK);
    if (S_ENDGAME_ON && (np_w < S_EG_PHASE || np_b < S_EG_PHASE))
    for (int c = 0; c <= 1; c++) {
        const double sign = (c == side) ? 1.0 : -1.0;
        const double enemy_np = (!c == WHITE) ? np_w : np_b;
        const double phase = std::max(0.0, std::min(1.0,
            (S_EG_PHASE - enemy_np) / S_EG_PHASE));
        if (phase <= 0.0) continue;
        const int king = lsb(w.bb[KING] & w.occ[c]);
        const int ek = lsb(w.bb[KING] & w.occ[!c]);
        double act = S_KING_CENTER * king_center(king);
        if (nonpawn_material(w, c) > enemy_np)
            act += S_KING_PROX * (7 - chebyshev(king, ek));
        score += sign * phase * act;
        const u64 own_pawns = w.bb[PAWN] & w.occ[c];
        for (u64 r = w.bb[ROOK] & w.occ[c]; r; r &= r - 1) {
            int s = lsb(r);
            u64 file_mask = 0x0101010101010101ULL << file_of(s);
            if (!(own_pawns & file_mask)) score += sign * phase * S_ROOK_OPEN;
            if (file_of(s) == file_of(ek) || rank_of(s) == rank_of(ek))
                score += sign * phase * S_ROOK_CUT;
        }
    }
    if (fog) {
        const u64 vis[2] = {vision(w, 0), vision(w, 1)};
        double fog_phase = 0.0;
        if (S_PAWN_FOG_SCALE != 0.0) {
            const u64 all = w.occ[0] | w.occ[1];
            const double npm = S_PIECE[KNIGHT] * popcnt(w.bb[KNIGHT] & all) + S_PIECE[BISHOP] * popcnt(w.bb[BISHOP] & all)
                             + S_PIECE[ROOK] * popcnt(w.bb[ROOK] & all) + S_PIECE[QUEEN] * popcnt(w.bb[QUEEN] & all);
            fog_phase = std::min(1.0, std::max(0.0, 1.0 - npm / S_START_NPM));
        }
        for (int c = 0; c <= 1; c++) {
            const double sign = (c == side) ? 1.0 : -1.0;
            const int king = lsb(w.bb[KING] & w.occ[c]);
            const int hidden = popcnt(attackers_bb(w, king, !c) & ~vis[c]);
            const u64 key = (w.bb[KNIGHT] | w.bb[BISHOP] | w.bb[ROOK]
                             | w.bb[QUEEN] | w.bb[KING]) & w.occ[c];
            const int seen = popcnt(key & vis[!c]);
            // King exposure (mirror evaluator.fog_terms): unseen squares from
            // which an enemy piece could attack this king now or next move.
            const u64 unseen = ~vis[c], them = w.occ[!c];
            const u64 occ = w.occ[0] | w.occ[1];
            const int exposure = s_exposure(w, king, unseen, them, occ);
            int q_exposure = 0;
            for (u64 q = w.bb[QUEEN] & w.occ[c]; q; q &= q - 1)
                q_exposure += s_exposure(w, lsb(q), unseen, them, occ);
            double inv_attack = 0.0;
            if (S_INVIS_SCALE != 0.0) {
                // our pieces attacking their non-pawn pieces from squares outside their vision
                for (u64 tg = w.occ[!c] & ~w.bb[PAWN] & ~w.bb[KING]; tg; tg &= tg - 1) {
                    const int t = lsb(tg);
                    if (attackers_bb(w, t, c) & ~vis[!c]) inv_attack += S_INVIS_ATT * S_PIECE[type_at(w, t)];
                }
            }
            double p_exposure = 0.0;
            if (S_PIECE_EXPOSURE != 0.0) {
                const bool has_pawns = (w.bb[PAWN] & them) != 0;
                const u64 pawn_src = ~(RANK_MASK[0] | RANK_MASK[7]);
                const int ptypes[3] = {KNIGHT, BISHOP, ROOK};
                const double pcp[3] = {S_PEXP_N, S_PEXP_B, S_PEXP_R};
                for (int t = 0; t < 3; t++)
                    for (u64 b = w.bb[ptypes[t]] & w.occ[c]; b; b &= b - 1) {
                        const int s = lsb(b);
                        int ex = s_exposure(w, s, unseen, them, occ);
                        if (has_pawns) ex += popcnt(PAWN_ATT[c][s] & unseen & pawn_src);
                        if (ex) p_exposure += pcp[t] * ex * (attackers_bb(w, s, c) ? S_PEXP_DEF : 1.0);
                    }
            }
            score += sign * (-S_HIDDEN_ATT * hidden - S_SEEN_SCALE * S_SEEN_KEY * seen
                             - S_KQ_EXPOSURE * (S_EXPOSURE * exposure + S_QEXP_SCALE * S_QEXPOSURE * q_exposure)
                             - S_PIECE_EXPOSURE * p_exposure
                             + S_INVIS_SCALE * inv_attack
                             + S_VISION_SCALE * S_VISION_CP * popcnt(vis[c])
                             + S_PAWN_FOG_SCALE * S_PAWN_FOG_CP * fog_phase * popcnt(w.bb[PAWN] & w.occ[c]));
        }
    }
    return score;
}

struct SearchCtx { int side; bool use_q; long long nodes; };

// MVV-LVA ordering (Dec 3): among captures, grab the most valuable victim with
// the least valuable attacker first (PxQ before QxQ) — more alpha-beta cutoffs
// => deeper search in the same budget. Pure reordering: the min/max VALUE is
// unchanged (differential tests still exact), only node count drops. Promotions
// (victim type via to-square) and quiet moves score 0 and sort after captures.
inline double s_order_key(const World& w, const Move& m) {
    int victim = type_at(w, m.to);
    if (victim < 0) return 0.0;                       // quiet / ep / promo push
    int attacker = type_at(w, m.from);
    // victim value dominates; subtract a small attacker term for LVA tiebreak.
    return S_PIECE[victim] * 16.0 - (attacker < 0 ? 0.0 : S_PIECE[attacker]);
}

inline void s_order_captures_first(const World& w, std::vector<Move>& mv) {
    std::stable_sort(mv.begin(), mv.end(), [&](const Move& a, const Move& b) {
        return s_order_key(w, a) > s_order_key(w, b);
    });
}

double s_qsearch(const World& w, SearchCtx& ctx, double alpha, double beta, int qdepth) {
    ctx.nodes++;
    double terminal;
    if (s_terminal(w, ctx.side, &terminal)) return terminal;
    const bool maximizing = (int)w.turn == ctx.side;
    const double stand = s_eval(w, ctx.side, true);
    if (qdepth <= 0) return stand;
    // FoW's "in check": the MOVER's king is attacked. No stand-pat for
    // EITHER side — every move is searched, which is what turns qsearch
    // into trap/mate detection. (v5 audit fix: this previously applied only
    // to the maximizing side, letting the opponent "stand" on an eval that
    // doesn't price losing the king — our attacks were undervalued.)
    const int mover_king = lsb(w.bb[KING] & w.occ[w.turn]);
    const bool evade = attacked_by(w, mover_king, !w.turn);
    if (!evade) {
        if (maximizing) { if (stand >= beta) return stand; alpha = std::max(alpha, stand); }
        else { if (stand <= alpha) return stand; beta = std::min(beta, stand); }
    }
    // Non-evade qsearch = captures + en-passant + QUIET PROMOTIONS (audit:
    // promo pushes land on empty squares, so a plain capture mask missed
    // them — a 7th-rank passer was mispriced ~660cp at every leaf). The ep
    // pass is pawn-restricted: widening the global to_mask let any piece
    // "capture" the empty ep square as a cherry-picked quiet move.
    std::vector<Move> mv;
    if (!evade && w.ep > 0)
        gen_moves(w, w.bb[PAWN] & w.occ[w.turn], bit(w.ep), mv);
    std::vector<Move> more;
    gen_moves(w, ~0ULL, evade ? ~0ULL : w.occ[!w.turn], more);
    mv.insert(mv.end(), more.begin(), more.end());
    if (!evade) {
        gen_moves(w, w.bb[PAWN] & w.occ[w.turn],
                  (w.turn == WHITE ? RANK8 : RANK1) & ~(w.occ[0] | w.occ[1]),
                  more);
        mv.insert(mv.end(), more.begin(), more.end());
    }
    if (mv.empty()) {
        if (!evade) return stand;
        return maximizing ? -S_WIN : S_WIN;  // no legal moves = mover loses
    }
    s_order_captures_first(w, mv);
    double best = evade ? (maximizing ? -1e18 : 1e18) : stand;
    // Delta pruning (Dec 3): in a non-evade node, a capture that cannot drag
    // the stand-pat score to the far side of the window even granting the
    // victim's full value + a margin cannot change best — skip it. Sound
    // because captures are ordered high-victim first, so once one is futile all
    // remaining (lower-victim) ones are too -> break. NEVER prune a king
    // capture (±WIN) or an evasion node. Margin = a pawn of slack for the
    // positional terms the stand-pat eval carries.
    const double DELTA_MARGIN = S_PIECE[PAWN];
    for (const Move& m : mv) {
        if (!evade && S_DELTA_ON) {
            int victim = type_at(w, m.to);
            if (victim != KING) {
                double gain = (victim < 0 ? 0.0 : S_PIECE[victim]) + DELTA_MARGIN;
                if (maximizing) { if (stand + gain <= alpha) break; }
                else { if (stand - gain >= beta) break; }
            }
        }
        World child = w;
        push(child, m);
        double v = s_qsearch(child, ctx, alpha, beta, qdepth - 1);
        if (maximizing) { best = std::max(best, v); alpha = std::max(alpha, v); }
        else { best = std::min(best, v); beta = std::min(beta, v); }
        if (alpha >= beta) break;
    }
    return best;
}

double s_search(const World& w, SearchCtx& ctx, int depth, double alpha, double beta) {
    ctx.nodes++;
    double terminal;
    if (s_terminal(w, ctx.side, &terminal)) return terminal;
    if (depth <= 0)
        return ctx.use_q ? s_qsearch(w, ctx, alpha, beta, S_QDEPTH)
                         : s_eval(w, ctx.side, true);
    std::vector<Move> mv;
    gen_moves(w, ~0ULL, ~0ULL, mv);
    const bool maximizing = (int)w.turn == ctx.side;
    // Referee rule: a mover with no pseudo-legal moves LOSES (referee.py's
    // 'No legal moves'); qsearch already encoded this, full-width now too.
    if (mv.empty()) return maximizing ? -S_WIN : S_WIN;
    s_order_captures_first(w, mv);
    double best = maximizing ? -1e18 : 1e18;
    for (const Move& m : mv) {
        World child = w;
        push(child, m);
        double v = s_search(child, ctx, depth - 1, alpha, beta);
        if (maximizing) { best = std::max(best, v); alpha = std::max(alpha, v); }
        else { best = std::min(best, v); beta = std::min(beta, v); }
        if (alpha >= beta) break;
    }
    return best;
}
// ===================== end search kernel (P3, David) =======================

}  // namespace

#ifdef _WIN32
#define FT_API extern "C" __declspec(dllexport)
#else
#define FT_API extern "C" __attribute__((visibility("default")))
#endif

FT_API void* ft_new(int side, unsigned long long seed) { return new Tracker(side ? WHITE : BLACK, seed); }
FT_API void ft_free(void* h) { delete static_cast<Tracker*>(h); }
FT_API void ft_set_cap(void* h, long long cap) { static_cast<Tracker*>(h)->cap = cap; }
// Belief prior for the NEXT ft_update only: 64x7 log-probs, row = original
// square, col 0 = no enemy piece, cols 1..6 = enemy P,N,B,R,Q,K. keep_top in
// (0,1] = share of the cap filled by top-scored worlds (rest uniform).
FT_API void ft_set_prior(void* h, const double* table, double keep_top) {
    auto* t = static_cast<Tracker*>(h);
    for (int s = 0; s < 64; s++)
        for (int c = 0; c < 7; c++) t->prior[s][c] = table[s * 7 + c];
    t->keep_top = std::min(1.0, std::max(0.0, keep_top));
    t->has_prior = true;
}
FT_API long long ft_update(void* h, const char* obs, double budget_s) { return static_cast<Tracker*>(h)->update(obs, budget_s); }
FT_API long long ft_record_move(void* h, int from, int to, int promo) { return static_cast<Tracker*>(h)->record_move(from, to, promo); }
FT_API long long ft_size(void* h) { return (long long)static_cast<Tracker*>(h)->worlds.size(); }
FT_API void ft_world(void* h, long long i, unsigned long long* out) { to_fields(static_cast<Tracker*>(h)->worlds[(size_t)i], out); }
// Bulk export: writes min(n, size) worlds as 11 u64 fields each; returns count.
FT_API long long ft_dump(void* h, unsigned long long* out, long long n) {
    auto* t = static_cast<Tracker*>(h);
    long long count = std::min(n, (long long)t->worlds.size());
    for (long long i = 0; i < count; i++) to_fields(t->worlds[(size_t)i], out + 11 * i);
    return count;
}
FT_API long long ft_danger_index(void* h) { return static_cast<Tracker*>(h)->danger_index(); }
FT_API long long ft_rebuild(void* h, double budget_s, long long beam) { return static_cast<Tracker*>(h)->rebuild(budget_s, beam); }
FT_API void ft_set_single(void* h, const unsigned long long* in) {
    auto* t = static_cast<Tracker*>(h);
    t->worlds.assign(1, from_fields(in));
}
FT_API void ft_stats(void* h, long long* out) {
    auto* t = static_cast<Tracker*>(h);
    out[0] = t->stat_capped; out[1] = t->stat_truncated; out[2] = t->stat_candidates;
}

// ---- search kernel exports (P3; board as the same 11-u64 field layout) ----
FT_API void ft_set_endgame(int on) { S_ENDGAME_ON = on != 0; }
FT_API void ft_set_piece_exposure(double scale) { S_PIECE_EXPOSURE = scale; }
FT_API void ft_set_kq_exposure(double scale) { S_KQ_EXPOSURE = scale; }
FT_API void ft_set_queen_exposure(double scale) { S_QEXP_SCALE = scale; }
FT_API void ft_set_seen_key(double scale) { S_SEEN_SCALE = scale; }
FT_API void ft_set_vision(double scale) { S_VISION_SCALE = scale; }
FT_API void ft_set_pawn_fog(double scale) { S_PAWN_FOG_SCALE = scale; }
FT_API void ft_set_park(void* h, long long cap) { static_cast<Tracker*>(h)->park_cap = cap; }
FT_API void ft_park_stats(void* h, long long* out) {
    auto* t = static_cast<Tracker*>(h);
    out[0] = t->stat_park_groups; out[1] = t->stat_park_merged; out[2] = t->stat_park_dropped;
    out[3] = t->stat_park_recovered; out[4] = (long long)t->parked.size();
    out[5] = t->parked.empty() ? 0 : (long long)t->parked.front().v.size();
}
FT_API void ft_set_invisible_attack(double scale) { S_INVIS_SCALE = scale; }
FT_API void ft_set_delta(int on) { S_DELTA_ON = on != 0; }
FT_API double ft_eval(const unsigned long long* fields, int side, int fog) {
    World w = from_fields(fields);
    return s_eval(w, side ? WHITE : BLACK, fog != 0);
}
FT_API double ft_search(const unsigned long long* fields, int side, int depth,
                        int use_qsearch, long long* nodes_out) {
    World w = from_fields(fields);
    SearchCtx ctx{side ? WHITE : BLACK, use_qsearch != 0, 0};
    double value = s_search(w, ctx, depth, -1e18, 1e18);
    if (nodes_out) *nodes_out = ctx.nodes;
    return value;
}

// Breadth pass (P3, Dec 3): quiescence value of every (world, our-move) pair over
// an ARBITRARY world list, in one call. The planner's rounds search 16-32 sampled
// worlds deeply; this prices the 1-ply-visible material picture (hanging pieces,
// exchanges, king captures) over the FULL scored set (<=1536 worlds) and is used
// as a control variate: V = V_deep(sample) + (B_full - B_sample). Arena losses
// rlkq4lbn/w834e5ye: a queen taken by a hidden rook/knight present in 18% of the
// belief mass but in none of the sampled worlds.
//   fields: n_worlds x 11 u64 (to_fields layout), us to move in every world;
//   moves:  n_moves x 3 int8 (from, to, promo piece index or -1);
//   out:    n_moves x n_worlds doubles, FT_BREADTH_ILLEGAL where the move is not
//           pseudo-legal in that world (caller renormalises).
const double FT_BREADTH_ILLEGAL = -1e300;
FT_API void ft_qsearch_batch(const unsigned long long* fields, long long n_worlds,
                             const signed char* moves, long long n_moves, int side,
                             double* out) {
    std::vector<Move> legal;
    for (long long wi = 0; wi < n_worlds; wi++) {
        World w = from_fields(fields + wi * 11);
        gen_moves(w, ~0ULL, ~0ULL, legal);
        for (long long mi = 0; mi < n_moves; mi++) {
            const Move m{moves[mi * 3], moves[mi * 3 + 1], moves[mi * 3 + 2]};
            bool ok = false;
            for (const Move& l : legal)
                if (l.from == m.from && l.to == m.to && l.promo == m.promo) { ok = true; break; }
            if (!ok) { out[mi * n_worlds + wi] = FT_BREADTH_ILLEGAL; continue; }
            World child = w;
            push(child, m);
            SearchCtx ctx{side ? WHITE : BLACK, true, 0};
            out[mi * n_worlds + wi] = s_qsearch(child, ctx, -1e18, 1e18, S_QDEPTH);
        }
    }
}
