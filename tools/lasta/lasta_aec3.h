#ifndef LASTA_AEC3_H
#define LASTA_AEC3_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LastaAec3 LastaAec3;

typedef struct LastaAec3Stats {
    float erle_db;
    float erl_db;
    float residual_echo_likelihood;
    int32_t delay_ms;
    int32_t has_erle;
} LastaAec3Stats;

/* Create an ASR-tuned WebRTC AEC3 processor.
 * sample_rate_hz: 16000 or 48000 (10 ms frames = sample_rate_hz / 100).
 * render_channels: 1 (mono) or 2 (stereo MISO — recommended for MacBook Pro speakers).
 * capture_channels: 1.
 */
LastaAec3* lasta_aec3_create(int32_t sample_rate_hz,
                                 int32_t render_channels,
                                 int32_t capture_channels);

void lasta_aec3_destroy(LastaAec3* handle);

/* Soft-reset internal filter/delay state (e.g. on route change or discontinuity). */
void lasta_aec3_reset(LastaAec3* handle);

/* Hint the stream delay (ms) between render reference and capture mic. */
void lasta_aec3_set_stream_delay_ms(LastaAec3* handle, int32_t delay_ms);

/* Feed 10 ms stereo deinterleaved render reference (float32 in [-1, 1]). */
int32_t lasta_aec3_process_render_stereo(LastaAec3* handle,
                                           const float* left_10ms,
                                           const float* right_10ms,
                                           int32_t num_frames);

/* Feed 10 ms mono render reference (float32 in [-1, 1]). */
int32_t lasta_aec3_process_render_mono(LastaAec3* handle,
                                         const float* mono_10ms,
                                         int32_t num_frames);

/* Process 10 ms mono capture mic frame (float32 in [-1, 1]) -> echo-cancelled output. */
int32_t lasta_aec3_process_capture(LastaAec3* handle,
                                     const float* mic_in_10ms,
                                     float* mic_out_10ms,
                                     int32_t num_frames);

/* Query latest WebRTC AEC3 telemetry. */
void lasta_aec3_get_stats(LastaAec3* handle, LastaAec3Stats* out_stats);

#ifdef __cplusplus
}
#endif

#endif /* LASTA_AEC3_H */
