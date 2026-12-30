#pragma once

#include <atomic>
#include <cstring>

namespace d52 {

inline std::atomic<int> evidence{0};
inline constexpr char key[] = "session.force_spinning_stop";

inline bool ok(const OrtApi *api, OrtStatus *status) {
    if (!status) return true;
    api->ReleaseStatus(status);
    return false;
}

inline bool absent(const OrtApi *api, const OrtSessionOptions *options, const char *name) {
    int found = -1;
    return ok(api, api->HasSessionConfigEntry(options, name, &found)) && found == 0;
}

inline bool matches(const OrtApi *api, const OrtSessionOptions *options,
                    const char *name, const char *expected) {
    char buffer[16] = {};
    size_t length = sizeof(buffer);
    return ok(api, api->GetSessionConfigEntry(options, name, buffer, &length)) &&
           length == std::strlen(expected) + 1 && length <= sizeof(buffer) &&
           std::memcmp(buffer, expected, length) == 0;
}

inline bool unchanged(const OrtApi *api, const OrtSessionOptions *options) {
    return absent(api, options, key) && absent(api, options, "session.intra_op.allow_spinning") &&
           matches(api, options, "session.disable_prepacking", "1") &&
           matches(api, options, "session.load_model_format", "ORT") &&
           matches(api, options, "session.use_ort_model_bytes_directly", "1") &&
           matches(api, options, "session.use_env_allocators", "1");
}

struct Options {
    const OrtApi *api;
    const OrtSessionOptions *original;
    OrtSessionOptions *copy = nullptr;
    ~Options() {
        if (copy && copy != original) api->ReleaseSessionOptions(copy);
    }
};

template <class Factory>
int session(const OrtApi *api, OrtSessionOptions *original, const char *mode, Factory create) {
    if (evidence.exchange(-1) != 0 || !api || !original || !mode || !unchanged(api, original))
        return 1;
    const bool park = std::strcmp(mode, "park") == 0;
    if (!park && std::strcmp(mode, "stock") != 0) return 1;
    Options options{api, original};
    if (park) {
        if (!ok(api, api->CloneSessionOptions(original, &options.copy)) ||
            !options.copy || options.copy == original || !unchanged(api, options.copy) ||
            !ok(api, api->AddSessionConfigEntry(options.copy, key, "1")) ||
            !matches(api, options.copy, key, "1") || !absent(api, original, key))
            return 1;
    }
    const int status = create(park ? options.copy : original);
    if (status != 0) return status;
    if (!unchanged(api, original) || (park && !matches(api, options.copy, key, "1"))) return 1;
    evidence.store(park ? 2 : 1);
    return 0;
}

}

extern "C" __attribute__((visibility("default"))) int d52_take() {
    return d52::evidence.exchange(0);
}
