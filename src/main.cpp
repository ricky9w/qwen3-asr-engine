#include "server.h"

#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

qasr::HttpServer* g_server = nullptr;
std::atomic<bool> g_stop_req{false};

void on_signal(int) {
    g_stop_req.store(true);
    if (g_server) g_server->stop();
}

std::string env_str(const char* name, const std::string& def) {
    const char* v = std::getenv(name);
    return (v && *v) ? std::string(v) : def;
}

double env_double(const char* name, double def) {
    const char* v = std::getenv(name);
    return (v && *v) ? std::atof(v) : def;
}

int env_int(const char* name, int def) {
    const char* v = std::getenv(name);
    return (v && *v) ? std::atoi(v) : def;
}

size_t env_size(const char* name, size_t def) {
    const char* v = std::getenv(name);
    return (v && *v) ? static_cast<size_t>(std::strtoull(v, nullptr, 10)) : def;
}

std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return "";
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::vector<std::string> load_api_keys() {
    std::vector<std::string> keys;
    std::string inline_keys = env_str("QASR_API_KEYS", "");
    if (!inline_keys.empty()) {
        std::stringstream ss(inline_keys);
        std::string item;
        while (std::getline(ss, item, ',')) {
            item = trim(item);
            if (!item.empty()) keys.push_back(item);
        }
    }
    std::string path = env_str("QASR_API_KEYS_FILE", "");
    if (!path.empty()) {
        std::ifstream f(path);
        if (!f) {
            fprintf(stderr, "[qasr] warning: cannot open QASR_API_KEYS_FILE=%s\n", path.c_str());
        } else {
            std::string line;
            while (std::getline(f, line)) {
                line = trim(line);
                if (!line.empty() && line[0] != '#') keys.push_back(line);
            }
        }
    }
    return keys;
}

} // namespace

int main() {
    qasr::ServerConfig cfg;
    cfg.host = env_str("QASR_HOST", "0.0.0.0");
    cfg.port = env_int("QASR_PORT", 8080);
    cfg.version = env_str("QASR_VERSION", "0.1.2");
    cfg.api_keys = load_api_keys();
    cfg.max_queue = env_size("QASR_MAX_QUEUE", 10);
    cfg.job_ttl_s = env_double("QASR_JOB_TTL_S", 3600.0);
    cfg.max_audio_s = env_double("QASR_MAX_AUDIO_S", 21600.0);
    cfg.max_upload_bytes = env_size("QASR_MAX_UPLOAD_BYTES", size_t(2) << 30);
    cfg.idle_unload_s = env_double("QASR_IDLE_UNLOAD_S", 0.0);
    std::string preload_str = env_str("QASR_PRELOAD", "0");
    cfg.preload = (preload_str == "1" || preload_str == "true" || preload_str == "TRUE" || preload_str == "yes");

    std::string models_dir = env_str("QASR_MODELS_DIR", "/models");
    cfg.engine.asr_llm_gguf = env_str("QASR_ASR_LLM_GGUF", models_dir + "/Qwen3-ASR-1.7B-Q8_0.gguf");
    cfg.engine.asr_mmproj_gguf = env_str("QASR_ASR_MMPROJ_GGUF", models_dir + "/mmproj-Qwen3-ASR-1.7B-Q8_0.gguf");
    cfg.engine.aligner_llm_gguf = env_str("QASR_ALIGNER_LLM_GGUF", models_dir + "/Qwen3-ForcedAligner-0.6B-Q8_0.gguf");
    cfg.engine.aligner_mmproj_gguf = env_str("QASR_ALIGNER_MMPROJ_GGUF", models_dir + "/mmproj-Qwen3-ForcedAligner-0.6B-bf16.gguf");
    cfg.engine.max_batch = env_int("QASR_MAX_BATCH", 44);
    cfg.engine.max_seq_len = env_int("QASR_MAX_SEQ_LEN", 640);
    cfg.engine.arena_bytes = env_size("QASR_ARENA_MB", 420) * 1024 * 1024;
    cfg.engine.load_timeout_s = env_double("QASR_LOAD_TIMEOUT_S", 180.0);

    if (cfg.api_keys.empty()) {
        fprintf(stderr, "no API key configured: set QASR_API_KEYS or QASR_API_KEYS_FILE\n");
        return 1;
    }

    try {
        qasr::HttpServer server(cfg);
        g_server = &server;
        std::signal(SIGINT, on_signal);
        std::signal(SIGTERM, on_signal);
        bool ok = server.listen_and_serve();
        g_server = nullptr;
        if (!ok && !g_stop_req.load()) {
            fprintf(stderr, "[qasr] failed to listen on %s:%d\n", cfg.host.c_str(), cfg.port);
            return 1;
        }
        return 0;
    } catch (const std::exception& ex) {
        fprintf(stderr, "[qasr] fatal: %s\n", ex.what());
        return 1;
    }
}
