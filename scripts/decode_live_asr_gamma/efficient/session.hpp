#include <atomic>
#include <cstdlib>
#include <string_view>
#include "onnxruntime_c_api.h"

namespace {
std::atomic<int> adaptive_session{-1};

int configure_streaming_ort(const OrtApi *api, OrtSessionOptions *options) {
    const char *requested = std::getenv("ADAPTIVE_ASR_SESSION");
    const std::string_view mode = requested ? requested : "native";
    const auto success = [api](OrtStatus *status) {
        if (!status) return true;
        api->ReleaseStatus(status);
        return false;
    };
    const auto matches = [&](const char *key, std::string_view expected) {
        char buffer[8] = {};
        size_t length = sizeof(buffer);
        return success(api->GetSessionConfigEntry(options, key, buffer, &length)) &&
               expected == buffer;
    };
    const char *pack = "session.disable_prepacking";
    const char *park = "session.force_spinning_stop";
    if (!matches(pack, "1")) return -2;
    if (mode == "native") return 0;
    if (mode == "pack" &&
        success(api->AddSessionConfigEntry(options, pack, "0")) &&
        matches(pack, "0")) return 1;
    if (mode == "park4" &&
        success(api->SetIntraOpNumThreads(options, 4)) &&
        success(api->AddSessionConfigEntry(options, park, "1")) &&
        matches(park, "1")) return 2;
    return -3;
}
}

extern "C" __attribute__((visibility("default"))) int adaptive_asr_session() {
    return adaptive_session.load();
}
