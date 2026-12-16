// C ABI bridge around Freedesktop WebRTC AudioProcessing 2.1 (AEC3, stereo MISO, ASR-tuned).

#include "lasta_aec3.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

#include "api/audio/audio_processing.h"
#include "api/audio/echo_canceller3_config.h"
#include "api/audio/echo_control.h"
#include "modules/audio_processing/aec3/echo_canceller3.h"

namespace {

class LastaAec3Factory final : public webrtc::EchoControlFactory {
 public:
  explicit LastaAec3Factory(const webrtc::EchoCanceller3Config& cfg) : cfg_(cfg) {}

  std::unique_ptr<webrtc::EchoControl> Create(int sample_rate_hz,
                                              int num_render_channels,
                                              int num_capture_channels) override {
    std::optional<webrtc::EchoCanceller3Config> mc_cfg;
    if (num_render_channels > 1) {
      mc_cfg = cfg_;
    }
    return std::make_unique<webrtc::EchoCanceller3>(
        cfg_, mc_cfg, sample_rate_hz,
        static_cast<size_t>(num_render_channels),
        static_cast<size_t>(num_capture_channels));
  }

 private:
  webrtc::EchoCanceller3Config cfg_;
};

webrtc::EchoCanceller3Config MakeAsrTunedAec3Config() {
  webrtc::EchoCanceller3Config cfg;
  // 24 blocks * 4ms = 96ms linear room impulse response (MacBook desk + near room tail).
  cfg.filter.refined.length_blocks = 24;
  cfg.filter.refined_initial.length_blocks = 16;
  cfg.filter.coarse.length_blocks = 16;
  cfg.filter.coarse_initial.length_blocks = 14;
  // Slightly wider delay headroom for macOS HAL / BT jitter.
  cfg.delay.delay_headroom_samples = 64;
  cfg.delay.hysteresis_limit_blocks = 1;
  // Keep linear echo cancellation strong while preserving near-end consonants for Parakeet ASR.
  cfg.echo_audibility.use_stationarity_properties = true;
  cfg.suppressor.nearend_tuning.max_dec_factor_lf = 0.35f;
  cfg.suppressor.nearend_tuning.max_inc_factor = 2.0f;
  webrtc::EchoCanceller3Config::Validate(&cfg);
  return cfg;
}

}  // namespace

struct LastaAec3 {
  int32_t sample_rate_hz = 16000;
  int32_t render_channels = 2;
  int32_t capture_channels = 1;
  int32_t frame_samples = 160;
  webrtc::scoped_refptr<webrtc::AudioProcessing> apm;
  webrtc::StreamConfig render_cfg;
  webrtc::StreamConfig capture_cfg;
  std::vector<float> tmp_in;
  std::vector<float> tmp_out;

  void InitApm() {
    auto aec_cfg = MakeAsrTunedAec3Config();
    webrtc::AudioProcessingBuilder builder;
    builder.SetEchoControlFactory(std::make_unique<LastaAec3Factory>(aec_cfg));
    apm = builder.Create();

    webrtc::AudioProcessing::Config cfg;
    cfg.pipeline.maximum_internal_processing_rate = sample_rate_hz;
    cfg.pipeline.multi_channel_render = (render_channels > 1);
    cfg.pipeline.multi_channel_capture = false;
    cfg.high_pass_filter.enabled = true;
    cfg.high_pass_filter.apply_in_full_band = true;
    cfg.echo_canceller.enabled = true;
    cfg.echo_canceller.mobile_mode = false;
    cfg.echo_canceller.enforce_high_pass_filtering = true;
    // ASR-critical: keep VoIP NS and AGC2 OFF so Parakeet phoneme boundaries stay crisp!
    cfg.noise_suppression.enabled = false;
    cfg.gain_controller1.enabled = false;
    cfg.gain_controller2.enabled = false;
    apm->ApplyConfig(cfg);
    apm->Initialize();
  }
};

extern "C" {

LastaAec3* lasta_aec3_create(int32_t sample_rate_hz,
                                 int32_t render_channels,
                                 int32_t capture_channels) {
  auto* st = new LastaAec3();
  st->sample_rate_hz = (sample_rate_hz == 48000) ? 48000 : 16000;
  st->render_channels = (render_channels >= 2) ? 2 : 1;
  st->capture_channels = 1;
  st->frame_samples = st->sample_rate_hz / 100;
  st->render_cfg = webrtc::StreamConfig(st->sample_rate_hz, st->render_channels);
  st->capture_cfg = webrtc::StreamConfig(st->sample_rate_hz, st->capture_channels);
  st->tmp_in.resize(static_cast<size_t>(st->frame_samples));
  st->tmp_out.resize(static_cast<size_t>(st->frame_samples));
  st->InitApm();
  return st;
}

void lasta_aec3_destroy(LastaAec3* handle) {
  delete handle;
}

void lasta_aec3_reset(LastaAec3* handle) {
  if (!handle) return;
  handle->InitApm();
}

void lasta_aec3_set_stream_delay_ms(LastaAec3* handle, int32_t delay_ms) {
  if (!handle || !handle->apm) return;
  int clamped = std::max(0, std::min(500, static_cast<int>(delay_ms)));
  handle->apm->set_stream_delay_ms(clamped);
}

int32_t lasta_aec3_process_render_stereo(LastaAec3* handle,
                                           const float* left_10ms,
                                           const float* right_10ms,
                                           int32_t num_frames) {
  if (!handle || !handle->apm || !left_10ms || !right_10ms) return -1;
  if (num_frames != handle->frame_samples) return -2;
  if (handle->render_channels == 1) {
    for (int i = 0; i < num_frames; ++i) {
      handle->tmp_in[static_cast<size_t>(i)] = 0.5f * (left_10ms[i] + right_10ms[i]);
    }
    const float* src[1] = {handle->tmp_in.data()};
    float* dst[1] = {handle->tmp_out.data()};
    return handle->apm->ProcessReverseStream(src, handle->render_cfg, handle->render_cfg, dst);
  }
  const float* src[2] = {left_10ms, right_10ms};
  float out_l[480];
  float out_r[480];
  float* dst[2] = {out_l, out_r};
  return handle->apm->ProcessReverseStream(src, handle->render_cfg, handle->render_cfg, dst);
}

int32_t lasta_aec3_process_render_mono(LastaAec3* handle,
                                         const float* mono_10ms,
                                         int32_t num_frames) {
  if (!handle || !handle->apm || !mono_10ms) return -1;
  if (num_frames != handle->frame_samples) return -2;
  if (handle->render_channels == 2) {
    return lasta_aec3_process_render_stereo(handle, mono_10ms, mono_10ms, num_frames);
  }
  const float* src[1] = {mono_10ms};
  float* dst[1] = {handle->tmp_out.data()};
  return handle->apm->ProcessReverseStream(src, handle->render_cfg, handle->render_cfg, dst);
}

int32_t lasta_aec3_process_capture(LastaAec3* handle,
                                     const float* mic_in_10ms,
                                     float* mic_out_10ms,
                                     int32_t num_frames) {
  if (!handle || !handle->apm || !mic_in_10ms || !mic_out_10ms) return -1;
  if (num_frames != handle->frame_samples) return -2;
  const float* src[1] = {mic_in_10ms};
  float* dst[1] = {mic_out_10ms};
  return handle->apm->ProcessStream(src, handle->capture_cfg, handle->capture_cfg, dst);
}

void lasta_aec3_get_stats(LastaAec3* handle, LastaAec3Stats* out_stats) {
  if (!out_stats) return;
  std::memset(out_stats, 0, sizeof(*out_stats));
  if (!handle || !handle->apm) return;
  auto st = handle->apm->GetStatistics();
  if (st.echo_return_loss_enhancement.has_value()) {
    out_stats->erle_db = static_cast<float>(*st.echo_return_loss_enhancement);
    out_stats->has_erle = 1;
  }
  if (st.echo_return_loss.has_value()) {
    out_stats->erl_db = static_cast<float>(*st.echo_return_loss);
  }
  if (st.residual_echo_likelihood.has_value()) {
    out_stats->residual_echo_likelihood = static_cast<float>(*st.residual_echo_likelihood);
  }
  if (st.delay_ms.has_value()) {
    out_stats->delay_ms = *st.delay_ms;
  }
}

}  // extern "C"
