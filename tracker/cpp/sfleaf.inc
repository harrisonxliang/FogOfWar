// Stockfish as gtcfr's leaf evaluator (Obscuro: one depth-1 MultiPV call on an expanded node
// scores all of its children). Stockfish runs as a separate process spoken to over UCI pipes:
// measured ~550 calls/s pipelined vs ~2.5k Stockfish nodes per call, so the pipe is not the cost.
// Included inside fowtrack.cpp's anonymous namespace. POSIX only; elsewhere sf_ok() is false and
// gtcfr keeps kernel leaves.

// (POSIX headers and `environ` are included at the top of fowtrack.cpp)

// FEN of a World (python-chess conventions: castling = rook-square mask, ep = square or -1).
std::string world_fen(const World& w) {
    static const char* PC = "pnbrqk";
    std::string s;
    for (int r = 7; r >= 0; r--) {
        int empty = 0;
        for (int f = 0; f < 8; f++) {
            const int q = sq(f, r);
            int t = -1;
            for (int k = 0; k < 6; k++) if (w.bb[k] & bit(q)) { t = k; break; }
            if (t < 0) { empty++; continue; }
            if (empty) { s += char('0' + empty); empty = 0; }
            const char c = PC[t];
            s += (w.occ[WHITE] & bit(q)) ? char(c - 32) : c;
        }
        if (empty) s += char('0' + empty);
        if (r) s += '/';
    }
    s += w.turn ? " w " : " b ";
    const u64 c = clean_castling(w);
    std::string cr;
    if (c & bit(7)) cr += 'K';
    if (c & bit(0)) cr += 'Q';
    if (c & bit(63)) cr += 'k';
    if (c & bit(56)) cr += 'q';
    s += cr.empty() ? "-" : cr;
    s += ' ';
    if (w.ep >= 0) { s += char('a' + file_of(w.ep)); s += char('1' + rank_of(w.ep)); }
    else s += '-';
    s += " 0 1";
    return s;
}

// UCI move text -> our Move (castling as king to its own rook's square, like gen_moves).
bool uci_to_move(const World& w, const char* u, Move& m) {
    if (!u[0] || !u[1] || !u[2] || !u[3]) return false;
    const int from = sq(u[0] - 'a', u[1] - '1'), to = sq(u[2] - 'a', u[3] - '1');
    if (from < 0 || from > 63 || to < 0 || to > 63) return false;
    m.from = (int8_t)from; m.to = (int8_t)to; m.promo = -1;
    switch (u[4]) {
        case 'n': m.promo = KNIGHT; break;
        case 'b': m.promo = BISHOP; break;
        case 'r': m.promo = ROOK; break;
        case 'q': m.promo = QUEEN; break;
        default: break;
    }
    if ((w.bb[KING] & bit(from)) && std::abs(file_of(to) - file_of(from)) == 2)
        m.to = (int8_t)sq(file_of(to) > file_of(from) ? 7 : 0, rank_of(from));
    return true;
}

std::string move_uci(const World& w, const Move& m) {
    int to = m.to;
    if ((w.bb[KING] & bit(m.from)) && (w.occ[w.turn ? WHITE : BLACK] & bit(m.to)))   // castling: king to g/c file
        to = sq(file_of(m.to) > file_of(m.from) ? 6 : 2, rank_of(m.from));
    std::string s;
    s += char('a' + file_of(m.from)); s += char('1' + rank_of(m.from));
    s += char('a' + file_of(to)); s += char('1' + rank_of(to));
    if (m.promo >= 0) s += "pnbrqk"[m.promo];
    return s;
}

struct SFEngine {
#ifndef _WIN32
    pid_t pid = -1;
    FILE* to = nullptr;
    FILE* from = nullptr;
#endif
    bool ok = false;
    long long calls = 0;
    char* line = nullptr;
    size_t cap = 0;

    bool readline() {
#ifndef _WIN32
        if (!from) return false;
        return getline(&line, &cap, from) > 0;
#else
        return false;
#endif
    }
    bool wait_for(const char* tok) {
        const size_t n = std::strlen(tok);
        while (readline()) if (std::strncmp(line, tok, n) == 0) return true;
        ok = false;
        return false;
    }
    void send(const std::string& s) {
#ifndef _WIN32
        if (!to) return;
        std::fputs(s.c_str(), to);
        std::fflush(to);
#endif
    }
    void stop() {
#ifndef _WIN32
        if (to) { std::fputs("quit\n", to); std::fflush(to); std::fclose(to); to = nullptr; }
        if (from) { std::fclose(from); from = nullptr; }
        if (pid > 0) { int st; waitpid(pid, &st, 0); pid = -1; }
#endif
        ok = false;
    }
    bool start(const char* path, int hash_mb) {
        stop();
#ifndef _WIN32
        std::signal(SIGPIPE, SIG_IGN);
        int in_p[2], out_p[2];
        if (pipe(in_p) || pipe(out_p)) return false;
        posix_spawn_file_actions_t fa;
        posix_spawn_file_actions_init(&fa);
        posix_spawn_file_actions_adddup2(&fa, in_p[0], 0);
        posix_spawn_file_actions_adddup2(&fa, out_p[1], 1);
        posix_spawn_file_actions_addclose(&fa, in_p[1]);
        posix_spawn_file_actions_addclose(&fa, out_p[0]);
        char* argv[] = {const_cast<char*>(path), nullptr};
        const int rc = posix_spawn(&pid, path, &fa, nullptr, argv, environ);
        posix_spawn_file_actions_destroy(&fa);
        close(in_p[0]); close(out_p[1]);
        if (rc != 0) { close(in_p[1]); close(out_p[0]); pid = -1; return false; }
        to = fdopen(in_p[1], "w");
        from = fdopen(out_p[0], "r");
        ok = true;
        send("uci\n");
        if (!wait_for("uciok")) { stop(); return false; }
        send("setoption name Threads value 1\nsetoption name Hash value " + std::to_string(hash_mb) +
             "\nsetoption name MultiPV value 256\nisready\n");
        if (!wait_for("readyok")) { stop(); return false; }
        return true;
#else
        (void)path; (void)hash_mb;
        return false;
#endif
    }

    // Depth-`depth` MultiPV scores of `w`'s legal moves (all, or only `only` when given),
    // centipawns from the side to move's view (mate -> +-100000). False if the engine failed.
    bool score(const World& w, int depth, const std::vector<Move>* only, std::vector<std::pair<Move, double>>& out) {
        out.clear();
        if (!ok) return false;
        std::string cmd = "position fen " + world_fen(w) + "\ngo depth " + std::to_string(depth);
        if (only && !only->empty()) {
            cmd += " searchmoves";
            for (const Move& m : *only) { cmd += ' '; cmd += move_uci(w, m); }
        }
        cmd += '\n';
        send(cmd);
        calls++;
        const std::string want = " depth " + std::to_string(depth) + " ";
        while (true) {
            if (!readline()) { ok = false; return false; }
            if (std::strncmp(line, "bestmove", 8) == 0) return true;
            if (std::strncmp(line, "info", 4) != 0 || !std::strstr(line, " multipv ")) continue;
            if (!std::strstr(line, want.c_str()) || std::strstr(line, "bound")) continue;
            const char* sc = std::strstr(line, " score ");
            const char* pv = std::strstr(line, " pv ");
            if (!sc || !pv) continue;
            double cp;
            if (std::strncmp(sc + 7, "cp ", 3) == 0) cp = std::atof(sc + 10);
            else if (std::strncmp(sc + 7, "mate ", 5) == 0) cp = std::atoi(sc + 12) > 0 ? 100000.0 : -100000.0;
            else continue;
            Move m;
            if (uci_to_move(w, pv + 4, m)) out.push_back({m, cp});
        }
    }
};
static SFEngine g_sf;
