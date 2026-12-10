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
#include <atomic>
#include <memory>
#include <mutex>
#include <thread>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>  // std::abs(int) — the search kernel's centrality term
#include <cstring>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#ifndef _WIN32
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <csignal>
extern char** environ;
#endif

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

    // Belief-guided cap (Dec 9): log p(class | square) from the belief model's per-square
    // marginals for the CURRENT observation (64 x 7: empty, enemy P N B R Q K; python-chess
    // squares). When set, the cap keeps the (1 - prior_random) share of `limit` with the
    // highest sum over enemy pieces of log p(piece) - log p(empty) (the weighter's score
    // up to a constant), and fills the rest uniformly from the remainder (diversity: a wrong
    // model must not remove the truth for good). Unset: uniform random subset (old rule).
    std::vector<double> prior;
    double prior_random = 0.25;
    double prior_score(const World& w) const {
        double sc = 0;
        const u64 them = w.occ[!side];
        for (int t = 0; t < 6; t++)
            for (u64 b = w.bb[t] & them; b; b &= b - 1) {
                const int q = lsb(b);
                sc += prior[q * 7 + t + 1] - prior[q * 7];
            }
        return sc;
    }

    void cap_in_place(std::vector<World>& v, long long limit) {
        if (limit <= 0 || (long long)v.size() <= limit) return;
        stat_capped++;
        if (!prior.empty()) {
            const size_t n = v.size();
            std::vector<std::pair<double, size_t>> sc(n);
            for (size_t i = 0; i < n; i++) sc[i] = {prior_score(v[i]), i};
            const long long top = std::max(0LL, std::min(limit, (long long)std::llround(limit * (1.0 - prior_random))));
            std::nth_element(sc.begin(), sc.begin() + top, sc.end(),
                             [](const std::pair<double, size_t>& a, const std::pair<double, size_t>& b) { return a.first > b.first; });
            std::vector<World> out;
            out.reserve((size_t)limit);
            for (long long i = 0; i < top; i++) out.push_back(v[sc[(size_t)i].second]);
            for (long long i = top; i < limit; i++) {        // uniform from the rest
                std::uniform_int_distribution<long long> d(i, (long long)n - 1);
                std::swap(sc[(size_t)i], sc[(size_t)d(rng)]);
                out.push_back(v[sc[(size_t)i].second]);
            }
            v.swap(out);
            return;
        }
        for (long long i = 0; i < limit; i++) {
            std::uniform_int_distribution<long long> d(i, (long long)v.size() - 1);
            std::swap(v[i], v[d(rng)]);
        }
        v.resize(limit);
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
        if (timed) std::shuffle(order.begin(), order.end(), rng);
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
        cap_in_place(out, limit);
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
        Obs m;
        if (!m.parse(obs, side)) return -1;
        history.push_back(std::string("o") + std::string(obs, 64));
        if (!expect_expand) {
            worlds = filter(worlds, m);
            expect_expand = true;
        } else {
            worlds = expand(worlds, m, budget_s, cap);
        }
        cap_in_place(worlds, cap);
        prev_obs.assign(obs, 64);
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
            score += sign * (-S_HIDDEN_ATT * hidden - S_SEEN_KEY * seen
                             - S_KQ_EXPOSURE * (S_EXPOSURE * exposure + S_QEXPOSURE * q_exposure)
                             - S_PIECE_EXPOSURE * p_exposure);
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
// ===================== root search (Dec 9): one call per board ===============
// Scores EVERY given root move on one board to the same depth, sharing a
// transposition table across moves and iterations. Same leaves as s_search
// (s_qsearch, fixed-perspective minimax for ctx side), plus: iterative
// deepening, TT (best move + bounds), TT/capture/killer/history ordering,
// principal-variation (null-window) search, and optionally null-move pruning
// and late-move reductions. flags: 1 TT, 2 PVS, 4 null move, 8 LMR.
struct TTEntry { u64 key; double val; int16_t depth; uint8_t flag; uint8_t gen; Move best; };
enum { TT_EXACT = 0, TT_LOWER = 1, TT_UPPER = 2 };
constexpr int TT_BITS = 18;
static std::vector<TTEntry> g_tt;
static uint8_t g_gen = 0;
static long long g_qnodes = 0, g_qcalls = 0;

// Pruning dials (ft_set_prune), the same rules for every move type:
//  lmr_depth, lmr_moves: reduce quiet moves from move number lmr_moves on, at depth >= lmr_depth
//  lmr_base, lmr_div:    reduction = floor(lmr_base + ln(depth) * ln(move number) / lmr_div), >= 1
//  nmp_depth, nmp_r, nmp_div: null move at depth >= nmp_depth, R = nmp_r + depth / nmp_div
//  fut_depth, fut_margin: frontier futility at depth <= fut_depth, margin fut_margin * depth
//  lmp_depth, lmp_base:  late-move pruning: at depth <= lmp_depth skip quiet moves after lmp_base + depth^2
//  qsee: in the leaf capture search, skip captures by a more valuable piece onto a defended square
struct Prune {
    double lmr_depth = 3, lmr_moves = 3, lmr_base = 0.75, lmr_div = 2.25;
    double nmp_depth = 3, nmp_r = 2, nmp_div = 6;
    double fut_depth = 1, fut_margin = 200;
    double lmp_depth = 0, lmp_base = 3;
    double qsee = 0;
};
static Prune g_prune;

struct RCtx {
    int side; long long nodes, max_nodes; bool stop, tt, pvs, nmp, lmr, fut;
    Move killers[64][2];
    int history[2][64][64];
};

inline bool same_move(const Move& a, const Move& b) { return a.from == b.from && a.to == b.to && a.promo == b.promo; }
inline u64 world_key(const World& w) { return (u64)WorldHash()(w); }
inline bool r_quiet(const World& w, const Move& m) {
    if (m.promo >= 0 || type_at(w, m.to) >= 0) return false;
    if (m.to == w.ep && (w.bb[PAWN] & bit(m.from))) return false;
    return true;
}

// s_qsearch plus the optional qsee rule (identical when g_prune.qsee == 0).
double r_qsearch(const World& w, SearchCtx& ctx, double alpha, double beta, int qdepth) {
    ctx.nodes++;
    double terminal;
    if (s_terminal(w, ctx.side, &terminal)) return terminal;
    const bool maximizing = (int)w.turn == ctx.side;
    const double stand = s_eval(w, ctx.side, true);
    if (qdepth <= 0) return stand;
    const int mover_king = lsb(w.bb[KING] & w.occ[w.turn]);
    const bool evade = attacked_by(w, mover_king, !w.turn);
    if (!evade) {
        if (maximizing) { if (stand >= beta) return stand; alpha = std::max(alpha, stand); }
        else { if (stand <= alpha) return stand; beta = std::min(beta, stand); }
    }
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
        return maximizing ? -S_WIN : S_WIN;
    }
    s_order_captures_first(w, mv);
    double best = evade ? (maximizing ? -1e18 : 1e18) : stand;
    const double DELTA_MARGIN = S_PIECE[PAWN];
    for (const Move& m : mv) {
        int victim = type_at(w, m.to);
        if (!evade && S_DELTA_ON && victim != KING) {
            double gain = (victim < 0 ? 0.0 : S_PIECE[victim]) + DELTA_MARGIN;
            if (maximizing) { if (stand + gain <= alpha) break; }
            else { if (stand - gain >= beta) break; }
        }
        if (!evade && g_prune.qsee > 0 && victim >= 0 && victim != KING) {
            int att = type_at(w, m.from);
            if (att >= 0 && att != KING && S_PIECE[att] > S_PIECE[victim] + 1e-9
                && attacked_by(w, m.to, !w.turn)) continue;
        }
        World child = w;
        push(child, m);
        double v = r_qsearch(child, ctx, alpha, beta, qdepth - 1);
        if (maximizing) { best = std::max(best, v); alpha = std::max(alpha, v); }
        else { best = std::min(best, v); beta = std::min(beta, v); }
        if (alpha >= beta) break;
    }
    return best;
}

double r_search(const World& w, RCtx& c, int depth, double alpha, double beta, int ply, bool allow_null) {
    c.nodes++;
    if (c.max_nodes > 0 && c.nodes > c.max_nodes) { c.stop = true; return 0; }
    double terminal;
    if (s_terminal(w, c.side, &terminal)) return terminal;
    if (depth <= 0) {
        SearchCtx q{c.side, true, 0};
        double v = r_qsearch(w, q, alpha, beta, S_QDEPTH);
        c.nodes += q.nodes; g_qnodes += q.nodes; g_qcalls++;
        return v;
    }
    const bool maximizing = (int)w.turn == c.side;
    const double a0 = alpha, b0 = beta;
    const u64 key = c.tt ? world_key(w) : 0;
    TTEntry* e = c.tt ? &g_tt[key & ((1ULL << TT_BITS) - 1)] : nullptr;
    Move tt_move{-1, -1, -1};
    if (e && e->gen == g_gen && e->key == key) {
        tt_move = e->best;
        if (e->depth >= depth) {
            if (e->flag == TT_EXACT) return e->val;
            if (e->flag == TT_LOWER && e->val >= beta) return e->val;
            if (e->flag == TT_UPPER && e->val <= alpha) return e->val;
        }
    }
    const int mover_king = lsb(w.bb[KING] & w.occ[w.turn]);
    const bool evade = attacked_by(w, mover_king, !w.turn);
    if (c.nmp && allow_null && !evade && depth >= (int)g_prune.nmp_depth && ply > 1
        && (w.occ[w.turn] & ~(w.bb[PAWN] | w.bb[KING]))) {
        World n = w; n.turn = !n.turn; n.ep = -1;
        const int R = (int)(g_prune.nmp_r + depth / std::max(1.0, g_prune.nmp_div));
        if (maximizing) {
            double v = r_search(n, c, depth - 1 - R, beta - 1, beta, ply + 1, false);
            if (c.stop) return 0;
            if (v >= beta) return beta;
        } else {
            double v = r_search(n, c, depth - 1 - R, alpha, alpha + 1, ply + 1, false);
            if (c.stop) return 0;
            if (v <= alpha) return alpha;
        }
    }
    std::vector<Move> mv;
    gen_moves(w, ~0ULL, ~0ULL, mv);
    if (mv.empty()) return maximizing ? -S_WIN : S_WIN;
    const int k = std::min(ply, 63);
    // Futility (frontier): at depth 1, outside evasions, a quiet move cannot lift a
    // static eval that is a margin short of the window; such moves are skipped.
    bool futile = false;
    if (c.fut && depth <= (int)g_prune.fut_depth && !evade) {
        const double stand = s_eval(w, c.side, true), margin = g_prune.fut_margin * depth;
        futile = maximizing ? (stand + margin <= alpha) : (stand - margin >= beta);
    }
    std::vector<std::pair<double, int>> order(mv.size());
    for (size_t i = 0; i < mv.size(); i++) {
        const Move& m = mv[i];
        double s;
        if (same_move(m, tt_move)) s = 1e9;
        else if (!r_quiet(w, m)) s = 1e6 + s_order_key(w, m) + (m.promo == QUEEN ? 5e4 : 0);
        else if (same_move(m, c.killers[k][0])) s = 9e5;
        else if (same_move(m, c.killers[k][1])) s = 8e5;
        else s = c.history[w.turn][m.from][m.to];
        order[i] = {s, (int)i};
    }
    std::stable_sort(order.begin(), order.end(), [](const std::pair<double, int>& a, const std::pair<double, int>& b) { return a.first > b.first; });
    double best = maximizing ? -1e18 : 1e18;
    Move best_m = mv[order[0].second];
    int n = 0;
    for (const auto& oi : order) {
        const Move& m = mv[oi.second];
        const bool quiet = r_quiet(w, m);
        if (futile && quiet && n > 0) continue;
        if (c.fut && g_prune.lmp_depth > 0 && depth <= (int)g_prune.lmp_depth && quiet && !evade
            && n >= (int)(g_prune.lmp_base + depth * depth)) continue;
        World child = w;
        push(child, m);
        double v;
        if (n == 0 || !c.pvs) {
            v = r_search(child, c, depth - 1, alpha, beta, ply + 1, true);
        } else {
            int red = 0;
            if (c.lmr && quiet && !evade && depth >= (int)g_prune.lmr_depth && n >= (int)g_prune.lmr_moves && oi.first < 8e5) {
                red = (int)(g_prune.lmr_base + std::log((double)depth) * std::log((double)n + 1) / g_prune.lmr_div);
                red = std::max(1, std::min(red, depth - 1));
            }
            if (maximizing) {
                v = r_search(child, c, depth - 1 - red, alpha, alpha + 1, ply + 1, true);
                if (!c.stop && red && v > alpha) v = r_search(child, c, depth - 1, alpha, alpha + 1, ply + 1, true);
                if (!c.stop && v > alpha && v < beta) v = r_search(child, c, depth - 1, alpha, beta, ply + 1, true);
            } else {
                v = r_search(child, c, depth - 1 - red, beta - 1, beta, ply + 1, true);
                if (!c.stop && red && v < beta) v = r_search(child, c, depth - 1, beta - 1, beta, ply + 1, true);
                if (!c.stop && v < beta && v > alpha) v = r_search(child, c, depth - 1, alpha, beta, ply + 1, true);
            }
        }
        if (c.stop) return 0;
        n++;
        if (maximizing ? v > best : v < best) { best = v; best_m = m; }
        if (maximizing) alpha = std::max(alpha, v); else beta = std::min(beta, v);
        if (alpha >= beta) {
            if (quiet) {
                if (!same_move(m, c.killers[k][0])) { c.killers[k][1] = c.killers[k][0]; c.killers[k][0] = m; }
                c.history[w.turn][m.from][m.to] += depth * depth;
            }
            break;
        }
    }
    if (e) {
        e->key = key; e->val = best; e->depth = (int16_t)depth; e->gen = g_gen; e->best = best_m;
        e->flag = best <= a0 ? TT_UPPER : (best >= b0 ? TT_LOWER : TT_EXACT);
    }
    return best;
}
// ===================== end search kernel (P3, David) =======================

#include "sfleaf.inc"
#include "gtcfr.inc"
struct GCarry { std::unique_ptr<GTCFR> G; std::vector<double> ta; std::vector<int> roots; };
static GCarry g_carry;
// Stage C inputs for the next ft_gtcfr call: alternate value per board (NaN = new board:
// max(best leaf of its moves, v_prev), i.e. Obscuro's min{eval, v*} from the opponent's side)
static std::vector<double> g_alt;
static std::vector<long long> g_reuse;
static double g_alt_vprev = 0.0;


}  // namespace

#ifdef _WIN32
#define FT_API extern "C" __declspec(dllexport)
#else
#define FT_API extern "C" __attribute__((visibility("default")))
#endif

FT_API void* ft_new(int side, unsigned long long seed) { return new Tracker(side ? WHITE : BLACK, seed); }
FT_API void ft_free(void* h) { delete static_cast<Tracker*>(h); }
FT_API void ft_set_cap(void* h, long long cap) { static_cast<Tracker*>(h)->cap = cap; }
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
// Belief-guided cap: logp = 64 x 7 log-probabilities (NULL = back to the uniform cap).
FT_API void ft_set_prior(void* h, const double* logp, double random_share) {
    Tracker* t = static_cast<Tracker*>(h);
    if (!logp) { t->prior.clear(); return; }
    t->prior.assign(logp, logp + 64 * 7);
    t->prior_random = random_share;
}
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

// Root search (Dec 9): every given root move on ONE board (us to move), each
// searched to the same depth after the move, from `side`'s perspective (pass
// the opponent to mirror cpp_search(child, opponent, depth)). Iterative
// deepening 0..depth; the node budget stops a deeper iteration, and out holds
// the deepest COMPLETED iteration (depth 0 always completes). out_static gets
// s_eval(child, side, fog=false). Illegal moves: FT_BREADTH_ILLEGAL.
// Returns the completed depth.
FT_API int ft_root_search(const unsigned long long* fields, int side, const signed char* moves,
                          long long n_moves, int depth, long long max_nodes, int flags,
                          double* out, double* out_static, long long* nodes_out) {
    if (g_tt.empty()) g_tt.assign(1ULL << TT_BITS, TTEntry{0, 0, -1, 0, 0, {-1, -1, -1}});
    if (++g_gen == 0) { for (auto& e : g_tt) e.gen = 0; g_gen = 1; }
    World w = from_fields(fields);
    static RCtx c;
    std::memset(&c, 0, sizeof(c));
    for (auto& kk : c.killers) { kk[0] = {-1, -1, -1}; kk[1] = {-1, -1, -1}; }
    c.side = side ? WHITE : BLACK;
    c.tt = flags & 1; c.pvs = flags & 2; c.nmp = flags & 4; c.lmr = flags & 8; c.fut = flags & 16;
    // flags >> 8: root window margin in eval units (0 = every root move exact). Moves
    // worse than the board's best by more than the margin get a bound at the margin.
    const double margin = (double)(flags >> 8);
    const bool root_max = (int)w.turn == c.side;
    std::vector<Move> legal;
    gen_moves(w, ~0ULL, ~0ULL, legal);
    std::vector<int> ok(n_moves, 0);
    std::vector<World> kids(n_moves);
    for (long long i = 0; i < n_moves; i++) {
        const Move m{moves[i * 3], moves[i * 3 + 1], moves[i * 3 + 2]};
        for (const Move& l : legal) if (same_move(l, m)) { ok[i] = 1; break; }
        if (!ok[i]) { out[i] = -1e300; out_static[i] = 0; continue; }
        kids[i] = w; push(kids[i], m);
        out_static[i] = s_eval(kids[i], c.side, false);
    }
    std::vector<double> cur(n_moves, 0.0);
    std::vector<long long> ord;
    for (long long i = 0; i < n_moves; i++) if (ok[i]) ord.push_back(i);
    int done = -1;
    for (int d = 0; d <= depth; d++) {
        c.max_nodes = d == 0 ? 0 : max_nodes;
        c.stop = false;
        if (d > 0 && margin > 0)          // best first, by the previous iteration
            std::stable_sort(ord.begin(), ord.end(), [&](long long a, long long b) {
                return root_max ? out[a] > out[b] : out[a] < out[b]; });
        double best = root_max ? -1e18 : 1e18;
        for (size_t j = 0; j < ord.size() && !c.stop; j++) {
            const long long i = ord[j];
            double lo = -1e18, hi = 1e18;
            if (d > 0 && margin > 0 && j > 0 && std::abs(best) < S_WIN / 2) {
                if (root_max) lo = best - margin; else hi = best + margin;
            }
            cur[i] = r_search(kids[i], c, d, lo, hi, 1, true);
            if (root_max ? cur[i] > best : cur[i] < best) best = cur[i];
        }
        if (c.stop) break;
        for (long long i = 0; i < n_moves; i++) if (ok[i]) out[i] = cur[i];
        done = d;
    }
    if (nodes_out) *nodes_out = c.nodes;
    return done;
}

FT_API void ft_set_prune(const double* p) {
    g_prune.lmr_depth = p[0]; g_prune.lmr_moves = p[1]; g_prune.lmr_base = p[2]; g_prune.lmr_div = p[3];
    g_prune.nmp_depth = p[4]; g_prune.nmp_r = p[5]; g_prune.nmp_div = p[6];
    g_prune.fut_depth = p[7]; g_prune.fut_margin = p[8]; g_prune.lmp_depth = p[9]; g_prune.lmp_base = p[10];
    g_prune.qsee = p[11];
}
FT_API void ft_qstats(long long* out) { out[0] = g_qnodes; out[1] = g_qcalls; g_qnodes = g_qcalls = 0; }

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

// GT-CFR decision (Dec 9, gtcfr.inc). Boards: n_boards x 11 u64 (to_fields), us to move;
// weights: chance weight per board; moves: n_moves x 3 root moves; root_fixed: value of a
// root move (NaN = search it). params (doubles): [0] seconds, [1] node cap, [2] leaf depth,
// [3] kernel flags, [4] exploration share, [5] full-width plies before growth (test),
// [6] perfect-information keys (test), [7] seed, [8] minimum CFR iterations,
// [9] node cap per leaf search iteration (0 = none), [10] grow one history at a time (else whole sets).
// Out per root move: average strategy, value (average strategies), value against their
// best response, initial leaf value (mean over boards). stats: nodes, our sets, expanded
// sets, CFR iterations, leaf evaluations, simulations, max ply, leaf search nodes,
// root moves illegal on a board, deepest expanded set, set expansions skipped (cost).
// out_board (optional, n_moves x n_boards): per-board value against their best response.
FT_API int ft_gtcfr(const unsigned long long* fields, const double* weights, long long n_boards, int side,
                    const signed char* moves, long long n_moves, const double* root_fixed, const double* params,
                    double* out_sigma, double* out_q, double* out_qbr, double* out_leaf, long long* stats,
                    double* out_board, double* out_extra) {
    if (g_tt.empty()) g_tt.assign(1ULL << TT_BITS, TTEntry{0, 0, -1, 0, 0, {-1, -1, -1}});
    if (++g_gen == 0) { for (auto& e : g_tt) e.gen = 0; g_gen = 1; }
    const auto t0 = Clock::now();
    const double budget = params[0];
    const long long node_cap = (long long)params[1];
    auto Gp = std::make_unique<GTCFR>(side ? WHITE : BLACK, (int)params[2], (int)params[3], params[4], (u64)params[7]);
    GTCFR& G = *Gp;
    G.perfect = params[6] != 0;
    G.leaf_nodes_cap = (long long)params[9];
    G.hist_level = params[10] != 0;
    G.leaf_mode = (int)params[11]; G.sf_depth = (int)params[12]; G.sf_scale = params[13];
    // schedule (Obscuro: a CFR thread runs throughout; growth stops first, then CFR alone)
    const double cfr_share = std::min(0.95, std::max(0.05, params[14]));   // CFR's share of time while growing
    const double final_frac = std::min(0.9, std::max(0.0, params[15]));    // last part of the budget: CFR only
    const bool last_iterate = params[16] != 0;                             // play the last iterate, not the average
    const bool threaded = params[17] != 0;                                 // CFR and growth in two threads
    G.explore_mode = (int)params[19];
    G.opp_sets = params[20] != 0 && !G.perfect;
    G.root_fixed.assign(root_fixed, root_fixed + n_moves);
    G.deadline = t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(budget));
    G.nodes.reserve(1 << 16);
    G.sets.emplace_back();
    for (long long i = 0; i < n_moves; i++) G.sets[0].acts.push_back(Move{moves[3 * i], moves[3 * i + 1], moves[3 * i + 2]});
    std::vector<int> roots;
    std::vector<double> cum;
    double tot = 0;
    for (long long b = 0; b < n_boards; b++) {
        World w = from_fields(fields + 11 * b);
        int h = G.add_node(w, -1, G_US, weights[b]);
        G.nodes[h].set = 0;
        G.sets[0].hists.push_back(h);
        roots.push_back(h);
        tot += weights[b];
        cum.push_back(tot);
    }
    {
        GSet& S = G.sets[0];
        const size_t A = S.acts.size();
        S.off = 0;
        G.uQ.assign(A, 0.0); G.uM.assign(A, 0.0); G.uS.assign(A, 0.0); G.uSig.assign(A, 1.0 / A);
        S.expanded = true;
        // tree reuse: root b takes over old node g_reuse[b] of the kept tree (-1 = fresh)
        const bool reuse = params[23] != 0 && g_carry.G && (long long)g_reuse.size() == n_boards &&
                           g_carry.G->us == G.us && g_carry.G->opp_sets == G.opp_sets && !G.perfect;
        for (long long b = 0; b < n_boards; b++) {
            const int o = reuse ? (int)g_reuse[b] : -1;
            if (o >= 0 && o < (int)g_carry.G->nodes.size() && g_carry.G->nodes[o].type == G_US) {
                G.reused += G.adopt(*g_carry.G, roots[b], o); G.reused_roots++;
            } else G.expand_hist(roots[b]);
        }
    }
    if (params[22] != 0) {          // Stage C gadget
        G.gadget = true;
        G.force_mm = params[22] >= 2;
        G.gadget_init((int)n_boards);
        G.galt.assign(n_boards, 0.0);
        for (long long b = 0; b < n_boards; b++) {
            double a = (long long)g_alt.size() == n_boards ? g_alt[b] : std::nan("");
            if (std::isnan(a)) {
                const GNode& g = G.nodes[roots[b]];
                double best = 0;
                for (int j = 0; j < g.n; j++) {
                    const GNode& c = G.nodes[g.first + j];
                    if (c.set == -2) continue;
                    best = std::max(best, c.type == G_TERM ? c.leaf : c.leaf);
                }
                a = std::max(best, g_alt_vprev);
            }
            G.galt[b] = a;
        }
    }
    // optional full-width plies (tests): reply, our move, reply, ...
    for (int p = 0; p < (int)params[5]; p++) {
        const size_t n = G.nodes.size();
        for (size_t i = 0; i < n; i++) {
            if (G.nodes[i].expanded) continue;
            if (G.nodes[i].type == G_THEM) G.expand_them((int)i);
            else if (G.nodes[i].type == G_US && G.nodes[i].set >= 0) G.expand_set(G.nodes[i].set);
        }
    }
    const auto secs = [&]() { return std::chrono::duration<double>(Clock::now() - t0).count(); };
    if (G.explore_mode == 1) G.iterate();     // CFR must traverse the root before growth may descend
    double t_cfr = 0, t_sim = 0;
    long long sims = 0;
    const int min_iters = (int)params[8];
    int explorer = G_US;
    if (threaded) {
        std::mutex mu;
        std::atomic<bool> waiting(false), grow_done(false);
        G.mu = &mu; G.grow_waiting = &waiting;
        const double grow_until = budget * (1.0 - final_frac);
        std::thread grower([&]() {
            int ex = G_US;
            while (secs() < grow_until && (long long)G.nodes.size() < node_cap) {
                bool ok;
                {
                    waiting.store(true);
                    std::lock_guard<std::mutex> lk(mu);
                    waiting.store(false);
                    ok = G.simulate(roots, cum, ex);
                }
                ex = ex == G_US ? G_THEM : G_US;
                sims++;
                if (!ok) std::this_thread::yield();      // e.g. reached a node CFR has not traversed yet
            }
            grow_done.store(true);
        });
        while (secs() < budget || G.iters < min_iters) {
            while (waiting.load() && !grow_done.load()) std::this_thread::yield();   // let growth in first
            std::lock_guard<std::mutex> lk(mu);
            const double now = secs();
            G.iterate();
            t_cfr += secs() - now;
        }
        grower.join();
        G.mu = nullptr; G.grow_waiting = nullptr;
    }
    while (!threaded) {
        const double now = secs();
        if (now >= budget && G.iters >= min_iters) break;
        const bool grow = now < budget * (1.0 - final_frac) && (long long)G.nodes.size() < node_cap &&
                          t_sim * cfr_share <= (1.0 - cfr_share) * t_cfr;
        if (grow) {
            G.simulate(roots, cum, explorer);
            explorer = explorer == G_US ? G_THEM : G_US;
            sims++;
            t_sim += secs() - now;
        } else {
            G.iterate();
            t_cfr += secs() - now;
        }
    }
    // diagnostics (out_extra): per-board values against their best response now, then the Nash gap
    // per root move (our best response vs their strategy, our strategy vs their best response),
    // then optionally params[18] more seconds of CFR on the frozen tree and the gap again.
    // Layout: [boards x moves before] [gap_br_us m] [gap_br_them m] [after: br_us m] [br_them m]
    auto play_strats = [&](std::vector<double>& u, std::vector<double>& t) {
        if (last_iterate) { G.our_strategies(); G.their_strategies(); u = G.uSig; t = G.tSig; }
        else G.averages(u, t);
    };
    auto diag = [&](double* per_board, double* br_us, double* br_them) {
        std::vector<double> u, t;
        play_strats(u, t);
        G.forward(u.data(), t.data());
        G.backward(u.data(), t.data(), 1);
        std::vector<double> den(n_moves, 0.0);
        for (long long a = 0; a < n_moves; a++) { br_us[a] = 0; br_them[a] = 0; }
        for (long long b = 0; b < n_boards; b++) {
            const GNode& g = G.nodes[roots[b]];
            for (long long a = 0; a < n_moves; a++) {
                const GNode& c = G.nodes[g.first + a];
                if (per_board) per_board[a * n_boards + b] = c.set == -2 ? std::nan("") : c.v;
                br_them[a] += g.chance * c.v; den[a] += g.chance;
            }
        }
        G.brv.assign(G.nodes.size(), std::nan("")); G.brs.assign(G.sets.size(), -1);
        for (long long b = 0; b < n_boards; b++) {
            const GNode& g = G.nodes[roots[b]];
            for (long long a = 0; a < n_moves; a++) br_us[a] += g.chance * G.br_us_value(g.first + (int)a, t.data());
        }
        for (long long a = 0; a < n_moves; a++) if (den[a] > 0) { br_us[a] /= den[a]; br_them[a] /= den[a]; }
    };
    const long long mn = n_moves * n_boards;
    if (out_extra) {
        diag(out_extra, out_extra + mn, out_extra + mn + n_moves);
        const auto t1 = Clock::now();
        while (std::chrono::duration<double>(Clock::now() - t1).count() < params[18]) G.iterate();
    }
    std::vector<double> ua, ta;
    play_strats(ua, ta);
    std::vector<double> num(n_moves, 0.0), den(n_moves, 0.0), lf(n_moves, 0.0);
    G.forward(ua.data(), ta.data());
    G.backward(ua.data(), ta.data(), 0);
    for (int h : roots) {
        const GNode& g = G.nodes[h];
        for (int a = 0; a < g.n; a++) {
            num[a] += g.chance * G.nodes[g.first + a].v; den[a] += g.chance;
            lf[a] += g.chance * G.nodes[g.first + a].leaf;
        }
    }
    for (long long a = 0; a < n_moves; a++) {
        out_sigma[a] = ua[a];
        out_q[a] = den[a] > 0 ? num[a] / den[a] : 0;
        out_leaf[a] = den[a] > 0 ? lf[a] / den[a] : 0;
        num[a] = 0;
    }
    G.backward(ua.data(), ta.data(), 1);
    // value of each root move per board against their best response: per node (they know the
    // board) or, with opponent information sets, per information set given we commit to the move
    std::vector<double> brv((size_t)(n_moves * n_boards), 0.0);
    if (G.opp_sets) {
        G.prep_br_them(ua.data());
        for (long long a = 0; a < n_moves; a++) {
            G.tbv.assign(G.nodes.size(), std::nan("")); G.tbr.assign(G.tsets.size(), -1); G.cur_ra = (int)a;
            for (long long b = 0; b < n_boards; b++) {
                const GNode& g = G.nodes[roots[b]];
                brv[a * n_boards + b] = G.br_them_value(g.first + (int)a, ua.data());
            }
        }
    } else {
        for (long long b = 0; b < n_boards; b++) {
            const GNode& g = G.nodes[roots[b]];
            for (long long a = 0; a < n_moves; a++) brv[a * n_boards + b] = G.nodes[g.first + a].v;
        }
    }
    for (long long b = 0; b < n_boards; b++) {
        const GNode& g = G.nodes[roots[b]];
        for (long long a = 0; a < n_moves; a++) num[a] += g.chance * brv[a * n_boards + b];
    }
    for (long long a = 0; a < n_moves; a++) out_qbr[a] = den[a] > 0 ? num[a] / den[a] : 0;
    // per board (n_moves x n_boards): value against their best response; NaN where illegal
    if (out_board)
        for (long long b = 0; b < n_boards; b++) {
            const GNode& g = G.nodes[roots[b]];
            for (long long a = 0; a < n_moves; a++) {
                const GNode& c = G.nodes[g.first + a];
                out_board[a * n_boards + b] = c.set == -2 ? std::nan("") : brv[a * n_boards + b];
            }
        }
    long long exp_sets = 0, deep_set = 0, max_ply = 0;
    for (const GSet& S : G.sets) if (S.expanded) { exp_sets++; deep_set = std::max(deep_set, (long long)S.depth); }
    for (size_t i = 0; i < G.nodes.size(); i++) {
        if (G.nodes[i].expanded) continue;
        max_ply = std::max(max_ply, (long long)G.depth_of((int)i));
    }
    stats[0] = (long long)G.nodes.size(); stats[1] = (long long)G.sets.size(); stats[2] = exp_sets;
    stats[3] = G.iters; stats[4] = G.leaf_evals; stats[5] = sims; stats[6] = max_ply;
    stats[7] = G.leaf_search_nodes; stats[8] = G.illegal_root; stats[9] = deep_set; stats[10] = G.skipped;
    stats[11] = G.sf_calls; stats[12] = G.sf_fallback; stats[13] = g_sf.ok ? 1 : 0;
    {   // opponent information sets: how many, and how many merge more than one node
        long long multi = 0;
        for (const TSet& T : G.tsets) if (T.nodes.size() > 1) multi++;
        stats[14] = (long long)G.tsets.size(); stats[15] = multi;
    }
    if (out_extra) diag(nullptr, out_extra + mn + 2 * n_moves, out_extra + mn + 3 * n_moves);
    stats[19] = G.reused; stats[20] = G.reused_roots;
    if (G.gadget) {
        stats[16] = G.mm_iters; stats[17] = G.gmode;
        long long unsafe = 0;
        for (int i = 0; i < G.n_roots; i++) if (G.rEnt[i] > 0.01) unsafe++;
        stats[18] = unsafe;
    }
    if (params[21] != 0) {           // keep the tree for ft_gtcfr_carry (Stage B: weights of the next root)
        G.forward(ua.data(), ta.data());              // node values under the played strategies
        G.backward(ua.data(), ta.data(), 0);          // (alternate values of the next root, Stage C)
        g_carry.ta = ta; g_carry.roots = roots; g_carry.G = std::move(Gp);
    } else g_carry.G.reset();
    return 0;
}

// Stage B (Obscuro's KLUSS weights): after we play root move `move_idx` of the kept tree,
// every (root board, their reply) pair with mass = chance of the board x their strategy's
// probability of the reply (uniform over replies where their node was never expanded).
// Writes up to `cap` entries: root index, mass (summing to 1 over legal boards), the board
// after the reply (11 fields). Returns the count (-1: no kept tree).
FT_API long long ft_gtcfr_carry(long long move_idx, long long cap, long long* out_root, double* out_mass,
                                unsigned long long* out_fields, double* out_val, long long* out_node) {
    if (!g_carry.G) return -1;
    GTCFR& G = *g_carry.G;
    double tot = 0;
    for (int h : g_carry.roots) {
        const GNode& g = G.nodes[h];
        if (move_idx < 0 || move_idx >= g.n) return -1;
        if (G.nodes[g.first + move_idx].set != -2) tot += g.chance;
    }
    long long n = 0;
    std::vector<Move> rs;
    for (size_t b = 0; b < g_carry.roots.size(); b++) {
        const GNode& g = G.nodes[g_carry.roots[b]];
        const int k = g.first + (int)move_idx;
        const GNode& c = G.nodes[k];
        if (c.set == -2 || tot <= 0 || c.type != G_THEM) continue;    // illegal here, or the game ended
        auto put = [&](const World& w, double m, double v, long long node) {
            if (n >= cap) return;
            out_root[n] = (long long)b; out_mass[n] = m; to_fields(w, out_fields + 11 * n); out_val[n] = v;
            out_node[n] = node; n++;
        };
        if (c.expanded) {
            for (int j = 0; j < c.n; j++) {
                const GNode& d = G.nodes[c.first + j];
                put(d.w, g.chance / tot * g_carry.ta[c.set + j], d.v, d.type == G_US ? (long long)(c.first + j) : -1);
            }
        } else {
            rs.clear();
            gen_moves(c.w, ~0ULL, ~0ULL, rs);
            for (const Move& r : rs) { World x = c.w; push(x, r); put(x, g.chance / tot / rs.size(), std::nan(""), -1); }
        }
    }
    return n;
}
FT_API void ft_gtcfr_free() { g_carry.G.reset(); }
FT_API void ft_gtcfr_set_alt(const double* alt, long long n, double v_prev) {
    g_alt.assign(alt, alt + n); g_alt_vprev = v_prev;
}
FT_API void ft_gtcfr_set_reuse(const long long* old_nodes, long long n) { g_reuse.assign(old_nodes, old_nodes + n); }

// Stockfish leaf evaluator process (gtcfr leaf_mode 1). Returns 1 when the engine answered.
FT_API int ft_sf_start(const char* path, int hash_mb) { return g_sf.start(path, hash_mb) ? 1 : 0; }
FT_API void ft_sf_stop() { g_sf.stop(); }
// FEN of a board given as fields (tests)
FT_API void ft_world_fen(const unsigned long long* fields, char* out, int cap) {
    const std::string f = world_fen(from_fields(fields));
    std::snprintf(out, cap, "%s", f.c_str());
}
