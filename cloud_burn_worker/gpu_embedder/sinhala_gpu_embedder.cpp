// ============================================================================
// Sinhala Studio — Headless NVIDIA T4 Hardware GPU Flutter EGL Embedder
// ============================================================================
// Binds Flutter's official `libflutter_engine.so` directly to an offscreen
// NVIDIA Tesla T4 OpenGL ES 3.0 / EGL GPU context (ZERO X11, ZERO Wayland,
// ZERO software rendering!) so Skia renders 1080p captions, Gaussian neon
// glows, ColorWave shaders, particles, and Turbo Live curves directly on the
// T4 GPU's 2,560 CUDA cores instead of Colab's 2 Xeon vCPUs.
//
// Build (on Ubuntu x64 via GitHub Actions):
//   g++ -O2 -std=c++17 sinhala_gpu_embedder.cpp -I<embedder_hdr_dir> \
//       -L<embedder_lib_dir> -lflutter_engine -lEGL -lGLESv2 -ldl -lpthread \
//       -Wl,-rpath,'$ORIGIN' -o sinhala_gpu_embedder
// ============================================================================

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <flutter_embedder.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

#ifndef EGL_PLATFORM_DEVICE_EXT
#define EGL_PLATFORM_DEVICE_EXT 0x313F
#endif
#ifndef EGL_PLATFORM_SURFACELESS_MESA
#define EGL_PLATFORM_SURFACELESS_MESA 0x31DD
#endif

namespace {

std::atomic<bool> g_sig_stop{false};

void OnSignal(int) {
  g_sig_stop.store(true);
}

static bool ContainsIgnoreCase(const std::string& haystack, const std::string& needle) {
  auto it = std::search(
      haystack.begin(), haystack.end(),
      needle.begin(), needle.end(),
      [](char a, char b) {
        return std::tolower(static_cast<unsigned char>(a)) ==
               std::tolower(static_cast<unsigned char>(b));
      });
  return it != haystack.end();
}

static bool IsSoftwareRenderer(const std::string& vendor, const std::string& renderer) {
  const std::string combined = vendor + " " + renderer;
  return ContainsIgnoreCase(combined, "llvmpipe") ||
         ContainsIgnoreCase(combined, "softpipe") ||
         ContainsIgnoreCase(combined, "swiftshader") ||
         ContainsIgnoreCase(combined, "swrast");
}

static bool IsHardwareNvidia(const std::string& vendor, const std::string& renderer) {
  const std::string combined = vendor + " " + renderer;
  return ContainsIgnoreCase(combined, "nvidia") ||
         ContainsIgnoreCase(combined, "tesla") ||
         ContainsIgnoreCase(combined, "geforce") ||
         ContainsIgnoreCase(combined, "quadro");
}

struct ScheduledTask {
  uint64_t target_time_nanos;
  uint64_t seq;
  FlutterTask task;

  bool operator>(const ScheduledTask& other) const {
    if (target_time_nanos != other.target_time_nanos) {
      return target_time_nanos > other.target_time_nanos;
    }
    return seq > other.seq;
  }
};

struct DirectCaptureState;

struct EmbedderState {
  // EGL / GLES state
  EGLDisplay display = EGL_NO_DISPLAY;
  EGLConfig config = nullptr;
  EGLContext main_ctx = EGL_NO_CONTEXT;
  EGLSurface main_surface = EGL_NO_SURFACE;
  EGLContext res_ctx = EGL_NO_CONTEXT;
  EGLSurface res_surface = EGL_NO_SURFACE;
  EGLContext cap_ctx = EGL_NO_CONTEXT;
  EGLSurface cap_surface = EGL_NO_SURFACE;
  void* gles_dl = nullptr;

  std::string gl_vendor;
  std::string gl_renderer;
  std::string gl_version;
  bool is_hw_gpu = false;

  // Offscreen FBO (created lazily on Flutter's Raster Thread!)
  GLuint fbo = 0;
  GLuint color_tex = 0;
  GLuint ds_rbo = 0;
  uint32_t fbo_w = 0;
  uint32_t fbo_h = 0;

  // Optional Direct GPU FBO Capture + On-GPU Composite + BT.709 NV12 / Straight-RGBA SHM pipeline
  DirectCaptureState* direct_cap = nullptr;
  std::mutex present_mu;
  std::condition_variable present_cv;
  uint64_t present_seq = 0;
  uint32_t presented_token = 0;
  bool raster_in_progress = false;
  bool capture_in_progress = false;

  // Engine & platform task runner state
  FlutterEngine engine = nullptr;
  std::thread::id platform_thread_id;
  std::mutex loop_mu;
  std::condition_variable loop_cv;
  std::priority_queue<
      ScheduledTask,
      std::vector<ScheduledTask>,
      std::greater<ScheduledTask>> tasks;
  uint64_t task_seq = 0;
  std::queue<intptr_t> pending_vsyncs;
  std::atomic<bool> should_exit{false};
};

// Try to initialize EGL on a given display and verify OpenGL ES context + strings.
bool TryInitEglDisplay(EGLDisplay dpy, EmbedderState& st) {
  if (dpy == EGL_NO_DISPLAY) return false;
  EGLint major = 0, minor = 0;
  if (!eglInitialize(dpy, &major, &minor)) {
    return false;
  }
  if (!eglBindAPI(EGL_OPENGL_ES_API)) {
    eglTerminate(dpy);
    return false;
  }

  // Prefer ES3 with RGBA8 + Stencil8; fall back to minimal RGBA8 pbuffer (real rendering uses our own FBO!)
  const EGLint cfg_candidates[3][17] = {
      {
          EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
          EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
          EGL_RED_SIZE, 8,
          EGL_GREEN_SIZE, 8,
          EGL_BLUE_SIZE, 8,
          EGL_ALPHA_SIZE, 8,
          EGL_DEPTH_SIZE, 24,
          EGL_STENCIL_SIZE, 8,
          EGL_NONE,
      },
      {
          EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
          EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
          EGL_RED_SIZE, 8,
          EGL_GREEN_SIZE, 8,
          EGL_BLUE_SIZE, 8,
          EGL_ALPHA_SIZE, 8,
          EGL_NONE,
          EGL_NONE, EGL_NONE, EGL_NONE, EGL_NONE,
      },
      {
          EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
          EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT,
          EGL_RED_SIZE, 8,
          EGL_GREEN_SIZE, 8,
          EGL_BLUE_SIZE, 8,
          EGL_ALPHA_SIZE, 8,
          EGL_NONE,
          EGL_NONE, EGL_NONE, EGL_NONE, EGL_NONE,
      },
  };

  EGLConfig chosen_cfg = nullptr;
  EGLint num_cfgs = 0;
  int ctx_ver = 3;
  for (int i = 0; i < 3; ++i) {
    if (eglChooseConfig(dpy, cfg_candidates[i], &chosen_cfg, 1, &num_cfgs) && num_cfgs > 0) {
      ctx_ver = (i < 2) ? 3 : 2;
      break;
    }
  }
  if (!chosen_cfg) {
    eglTerminate(dpy);
    return false;
  }

  const EGLint pbuf_attribs[] = {EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE};
  EGLSurface main_surf = eglCreatePbufferSurface(dpy, chosen_cfg, pbuf_attribs);
  EGLSurface res_surf = eglCreatePbufferSurface(dpy, chosen_cfg, pbuf_attribs);
  if (main_surf == EGL_NO_SURFACE || res_surf == EGL_NO_SURFACE) {
    if (main_surf != EGL_NO_SURFACE) eglDestroySurface(dpy, main_surf);
    if (res_surf != EGL_NO_SURFACE) eglDestroySurface(dpy, res_surf);
    eglTerminate(dpy);
    return false;
  }

  EGLint ctx_attribs[] = {EGL_CONTEXT_CLIENT_VERSION, ctx_ver, EGL_NONE};
  EGLContext main_ctx = eglCreateContext(dpy, chosen_cfg, EGL_NO_CONTEXT, ctx_attribs);
  if (main_ctx == EGL_NO_CONTEXT && ctx_ver == 3) {
    ctx_attribs[1] = 2;
    main_ctx = eglCreateContext(dpy, chosen_cfg, EGL_NO_CONTEXT, ctx_attribs);
  }
  if (main_ctx == EGL_NO_CONTEXT) {
    eglDestroySurface(dpy, main_surf);
    eglDestroySurface(dpy, res_surf);
    eglTerminate(dpy);
    return false;
  }

  // Shared resource context for Flutter IO thread (async GPU texture uploads + readback!)
  EGLContext res_ctx = eglCreateContext(dpy, chosen_cfg, main_ctx, ctx_attribs);
  if (res_ctx == EGL_NO_CONTEXT) {
    // Non-fatal fallback: continue without shared resource context
    eglDestroySurface(dpy, res_surf);
    res_surf = EGL_NO_SURFACE;
  }

  // Dedicated shared capture context for Platform Thread Direct FBO -> NV12 / Straight-RGBA!
  EGLSurface cap_surf = eglCreatePbufferSurface(dpy, chosen_cfg, pbuf_attribs);
  EGLContext cap_ctx = EGL_NO_CONTEXT;
  if (cap_surf != EGL_NO_SURFACE) {
    cap_ctx = eglCreateContext(dpy, chosen_cfg, main_ctx, ctx_attribs);
    if (cap_ctx == EGL_NO_CONTEXT) {
      eglDestroySurface(dpy, cap_surf);
      cap_surf = EGL_NO_SURFACE;
    }
  }

  if (!eglMakeCurrent(dpy, main_surf, main_surf, main_ctx)) {
    if (cap_ctx != EGL_NO_CONTEXT) eglDestroyContext(dpy, cap_ctx);
    if (cap_surf != EGL_NO_SURFACE) eglDestroySurface(dpy, cap_surf);
    if (res_ctx != EGL_NO_CONTEXT) eglDestroyContext(dpy, res_ctx);
    eglDestroyContext(dpy, main_ctx);
    if (res_surf != EGL_NO_SURFACE) eglDestroySurface(dpy, res_surf);
    eglDestroySurface(dpy, main_surf);
    eglTerminate(dpy);
    return false;
  }

  const char* v = reinterpret_cast<const char*>(glGetString(GL_VENDOR));
  const char* r = reinterpret_cast<const char*>(glGetString(GL_RENDERER));
  const char* ver = reinterpret_cast<const char*>(glGetString(GL_VERSION));
  st.gl_vendor = v ? v : "Unknown";
  st.gl_renderer = r ? r : "Unknown";
  st.gl_version = ver ? ver : "Unknown";
  st.is_hw_gpu = !IsSoftwareRenderer(st.gl_vendor, st.gl_renderer);

  eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);

  st.display = dpy;
  st.config = chosen_cfg;
  st.main_ctx = main_ctx;
  st.main_surface = main_surf;
  st.res_ctx = res_ctx;
  st.res_surface = res_surf;
  st.cap_ctx = cap_ctx;
  st.cap_surface = cap_surf;
  return true;
}

void DestroyEgl(EmbedderState& st) {
  if (st.display == EGL_NO_DISPLAY) return;
  if (st.main_ctx != EGL_NO_CONTEXT && st.main_surface != EGL_NO_SURFACE) {
    if (eglMakeCurrent(st.display, st.main_surface, st.main_surface, st.main_ctx)) {
      if (st.fbo) glDeleteFramebuffers(1, &st.fbo);
      if (st.color_tex) glDeleteTextures(1, &st.color_tex);
      if (st.ds_rbo) glDeleteRenderbuffers(1, &st.ds_rbo);
      st.fbo = st.color_tex = st.ds_rbo = 0;
      eglMakeCurrent(st.display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    }
  }
  if (st.cap_ctx != EGL_NO_CONTEXT) eglDestroyContext(st.display, st.cap_ctx);
  if (st.res_ctx != EGL_NO_CONTEXT) eglDestroyContext(st.display, st.res_ctx);
  if (st.main_ctx != EGL_NO_CONTEXT) eglDestroyContext(st.display, st.main_ctx);
  if (st.cap_surface != EGL_NO_SURFACE) eglDestroySurface(st.display, st.cap_surface);
  if (st.res_surface != EGL_NO_SURFACE) eglDestroySurface(st.display, st.res_surface);
  if (st.main_surface != EGL_NO_SURFACE) eglDestroySurface(st.display, st.main_surface);
  eglTerminate(st.display);
  st.display = EGL_NO_DISPLAY;
  st.main_ctx = st.res_ctx = st.cap_ctx = EGL_NO_CONTEXT;
  st.main_surface = st.res_surface = st.cap_surface = EGL_NO_SURFACE;
}

bool InitHeadlessEgl(EmbedderState& st, bool allow_software) {
  st.gles_dl = dlopen("libGLESv2.so.2", RTLD_LAZY | RTLD_GLOBAL);
  if (!st.gles_dl) {
    st.gles_dl = dlopen("libGLESv2.so", RTLD_LAZY | RTLD_GLOBAL);
  }

  auto query_devices = reinterpret_cast<PFNEGLQUERYDEVICESEXTPROC>(
      eglGetProcAddress("eglQueryDevicesEXT"));
  auto get_platform_display = reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(
      eglGetProcAddress("eglGetPlatformDisplayEXT"));

  // Pass 1: Enumerate all EGL devices via EGL_PLATFORM_DEVICE_EXT and pick NVIDIA HW GPU first!
  if (query_devices && get_platform_display) {
    EGLDeviceEXT devices[16];
    EGLint num_devices = 0;
    if (query_devices(16, devices, &num_devices) && num_devices > 0) {
      // First pass: look specifically for hardware NVIDIA / non-software GPU
      for (EGLint i = 0; i < num_devices; ++i) {
        EGLDisplay dpy = get_platform_display(EGL_PLATFORM_DEVICE_EXT, devices[i], nullptr);
        EmbedderState probe;
        if (TryInitEglDisplay(dpy, probe)) {
          if (IsHardwareNvidia(probe.gl_vendor, probe.gl_renderer) || probe.is_hw_gpu) {
            st.display = probe.display;
            st.config = probe.config;
            st.main_ctx = probe.main_ctx;
            st.main_surface = probe.main_surface;
            st.res_ctx = probe.res_ctx;
            st.res_surface = probe.res_surface;
            st.cap_ctx = probe.cap_ctx;
            st.cap_surface = probe.cap_surface;
            st.gl_vendor = probe.gl_vendor;
            st.gl_renderer = probe.gl_renderer;
            st.gl_version = probe.gl_version;
            st.is_hw_gpu = probe.is_hw_gpu;
            return true;
          }
          DestroyEgl(probe);
        }
      }
      // Second pass (only if software allowed, e.g. CI smoke test)
      if (allow_software) {
        for (EGLint i = 0; i < num_devices; ++i) {
          EGLDisplay dpy = get_platform_display(EGL_PLATFORM_DEVICE_EXT, devices[i], nullptr);
          if (TryInitEglDisplay(dpy, st)) {
            return true;
          }
        }
      }
    }
  }

  // Pass 2: Try surfaceless / default display fallback
  if (get_platform_display) {
    EGLDisplay dpy = get_platform_display(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr);
    if (TryInitEglDisplay(dpy, st)) {
      if (st.is_hw_gpu || allow_software) return true;
      DestroyEgl(st);
    }
  }

  EGLDisplay dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
  if (TryInitEglDisplay(dpy, st)) {
    if (st.is_hw_gpu || allow_software) return true;
    DestroyEgl(st);
  }

  return false;
}

// ----------------------------------------------------------------------------
// Flutter OpenGL Renderer Callbacks (invoked on Flutter's Raster & IO threads)
// ----------------------------------------------------------------------------

bool OnMakeCurrent(void* user_data) {
  auto* st = static_cast<EmbedderState*>(user_data);
  return eglMakeCurrent(st->display, st->main_surface, st->main_surface, st->main_ctx) == EGL_TRUE;
}

bool OnClearCurrent(void* user_data) {
  auto* st = static_cast<EmbedderState*>(user_data);
  return eglMakeCurrent(st->display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT) == EGL_TRUE;
}

bool OnMakeResourceCurrent(void* user_data) {
  auto* st = static_cast<EmbedderState*>(user_data);
  if (st->res_ctx == EGL_NO_CONTEXT || st->res_surface == EGL_NO_SURFACE) {
    return false;
  }
  return eglMakeCurrent(st->display, st->res_surface, st->res_surface, st->res_ctx) == EGL_TRUE;
}

uint32_t OnFboWithFrameInfo(void* user_data, const FlutterFrameInfo* info) {
  auto* st = static_cast<EmbedderState*>(user_data);
  if (st->direct_cap != nullptr) {
    // Wait if Platform Thread is currently reading `st->color_tex` so Raster Thread
    // never clears or overwrites the FBO mid-capture (zero tearing / zero stale mix!).
    std::unique_lock<std::mutex> lk(st->present_mu);
    st->present_cv.wait(lk, [&] {
      return !st->capture_in_progress || st->should_exit.load() || g_sig_stop.load();
    });
    st->raster_in_progress = true;
  }
  const uint32_t w = std::max<uint32_t>(16u, info ? info->size.width : 32u);
  const uint32_t h = std::max<uint32_t>(16u, info ? info->size.height : 32u);

  if (st->fbo == 0 || st->fbo_w != w || st->fbo_h != h) {
    if (st->fbo == 0) glGenFramebuffers(1, &st->fbo);
    if (st->color_tex == 0) glGenTextures(1, &st->color_tex);
    if (st->ds_rbo == 0) glGenRenderbuffers(1, &st->ds_rbo);

    glBindTexture(GL_TEXTURE_2D, st->color_tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(w), static_cast<GLsizei>(h),
                 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(GL_TEXTURE_2D, 0);

    glBindRenderbuffer(GL_RENDERBUFFER, st->ds_rbo);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8,
                          static_cast<GLsizei>(w), static_cast<GLsizei>(h));
    glBindRenderbuffer(GL_RENDERBUFFER, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, st->fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, st->color_tex, 0);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, st->ds_rbo);

    const GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_COMPLETE) {
      std::fprintf(stderr, "[SinhalaGpuEmbedder] FBO incomplete: 0x%x (%ux%u)\n", status, w, h);
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    st->fbo_w = w;
    st->fbo_h = h;
  }

  return st->fbo;
}

bool OnPresentWithInfo(void* user_data, const FlutterPresentInfo* /*info*/) {
  auto* st = static_cast<EmbedderState*>(user_data);
  if (st && st->direct_cap != nullptr) {
    // Reading the 1x1 Frame-ID token pixel directly from `st->fbo` forces the GPU
    // to finish rendering `st->color_tex` without a redundant preceding `glFinish()`,
    // then `glFlush()` ensures immediate visibility to Platform Thread's shared `cap_ctx`.
    uint32_t tok = 0;
    if (st->fbo != 0 && st->fbo_w >= 2 && st->fbo_h >= 4) {
      GLint prev_fbo = 0;
      GLint prev_pack = 4;
      glGetIntegerv(GL_FRAMEBUFFER_BINDING, &prev_fbo);
      glGetIntegerv(GL_PACK_ALIGNMENT, &prev_pack);
      glBindFramebuffer(GL_FRAMEBUFFER, st->fbo);
      uint8_t px[4] = {0, 0, 0, 0};
      glPixelStorei(GL_PACK_ALIGNMENT, 1);
      glReadPixels(static_cast<GLint>(st->fbo_w / 2), 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
      glPixelStorei(GL_PACK_ALIGNMENT, prev_pack);
      glBindFramebuffer(GL_FRAMEBUFFER, static_cast<GLuint>(prev_fbo));
      glFlush();
      tok = (static_cast<uint32_t>(px[0]) << 16) |
            (static_cast<uint32_t>(px[1]) << 8) |
            static_cast<uint32_t>(px[2]);
    } else {
      glFinish();
    }
    {
      std::lock_guard<std::mutex> lk(st->present_mu);
      st->present_seq++;
      st->presented_token = tok;
      st->raster_in_progress = false;
    }
    st->present_cv.notify_all();
  } else {
    glFlush();
  }
  return true;
}

void* OnGlProcResolver(void* user_data, const char* name) {
  if (!name) return nullptr;
  void* ptr = reinterpret_cast<void*>(eglGetProcAddress(name));
  if (ptr) return ptr;
  auto* st = static_cast<EmbedderState*>(user_data);
  if (st && st->gles_dl) {
    ptr = dlsym(st->gles_dl, name);
    if (ptr) return ptr;
  }
  return dlsym(RTLD_DEFAULT, name);
}

// ----------------------------------------------------------------------------
// Platform Thread Task Runner, Vsync, Logging & Shutdown Channel
// ----------------------------------------------------------------------------

bool OnRunsOnCurrentThread(void* user_data) {
  auto* st = static_cast<EmbedderState*>(user_data);
  return std::this_thread::get_id() == st->platform_thread_id;
}

void OnPostPlatformTask(FlutterTask task, uint64_t target_time_nanos, void* user_data) {
  auto* st = static_cast<EmbedderState*>(user_data);
  {
    std::lock_guard<std::mutex> lock(st->loop_mu);
    st->tasks.push(ScheduledTask{target_time_nanos, st->task_seq++, task});
  }
  st->loop_cv.notify_one();
}

void OnVsyncCallback(void* user_data, intptr_t baton) {
  auto* st = static_cast<EmbedderState*>(user_data);
  {
    std::lock_guard<std::mutex> lock(st->loop_mu);
    st->pending_vsyncs.push(baton);
  }
  st->loop_cv.notify_one();
}

static bool CaptureDirectFrameToShm(
    EmbedderState& st,
    uint32_t frame_idx,
    uint32_t slot_idx,
    uint32_t flags);

void OnPlatformMessage(const FlutterPlatformMessage* msg, void* user_data) {
  auto* st = static_cast<EmbedderState*>(user_data);
  if (!msg) return;
  if (msg->channel && std::strcmp(msg->channel, "sinhala_studio/shutdown") == 0) {
    st->should_exit.store(true);
    st->loop_cv.notify_all();
    st->present_cv.notify_all();
    if (msg->response_handle && st->engine) {
      FlutterEngineSendPlatformMessageResponse(st->engine, msg->response_handle, nullptr, 0);
    }
    return;
  }
  if (msg->channel && std::strcmp(msg->channel, "sinhala_studio/get_present_seq") == 0) {
    uint64_t cur_seq = 0;
    {
      std::lock_guard<std::mutex> lk(st->present_mu);
      cur_seq = st->present_seq;
    }
    if (msg->response_handle && st->engine) {
      FlutterEngineSendPlatformMessageResponse(
          st->engine, msg->response_handle, reinterpret_cast<const uint8_t*>(&cur_seq), 8);
    }
    return;
  }
  if (msg->channel && std::strcmp(msg->channel, "sinhala_studio/capture_frame") == 0) {
    uint8_t status = 1;  // 0 = OK, 1 = ERROR
    if (msg->message && msg->message_size >= 12) {
      uint32_t fidx = 0, slot_idx = 0, flags = 0, expected_token = 0;
      std::memcpy(&fidx, msg->message + 0, 4);
      std::memcpy(&slot_idx, msg->message + 4, 4);
      std::memcpy(&flags, msg->message + 8, 4);
      if (msg->message_size >= 16) {
        std::memcpy(&expected_token, msg->message + 12, 4);
      }
      const bool skip_overlay = (flags & 1u) != 0;
      bool wait_ok = true;
      {
        std::unique_lock<std::mutex> lk(st->present_mu);
        if (!skip_overlay) {
          if (expected_token != 0) {
            wait_ok = st->present_cv.wait_for(lk, std::chrono::milliseconds(4000), [&] {
              return (!st->raster_in_progress && st->presented_token == expected_token) ||
                     st->should_exit.load() || g_sig_stop.load();
            });
            if (!wait_ok) {
              std::fprintf(stderr,
                           "[SinhalaDirectCap] ERROR: timed out waiting for frame token=0x%06x "
                           "(presented=0x%06x, raster=%d) at frame %u\n",
                           expected_token, st->presented_token,
                           st->raster_in_progress ? 1 : 0, fidx);
            }
          } else {
            // Overlay-reuse path: still ensure Raster Thread is not mid-draw on `st->color_tex`.
            wait_ok = st->present_cv.wait_for(lk, std::chrono::milliseconds(4000), [&] {
              return !st->raster_in_progress || st->should_exit.load() || g_sig_stop.load();
            });
          }
          if (wait_ok) {
            st->capture_in_progress = true;
          }
        }
      }
      if (wait_ok && CaptureDirectFrameToShm(*st, fidx, slot_idx, flags)) {
        status = 0;
      }
      if (!skip_overlay) {
        {
          std::lock_guard<std::mutex> lk(st->present_mu);
          st->capture_in_progress = false;
        }
        st->present_cv.notify_all();
      }
    }
    if (msg->response_handle && st->engine) {
      FlutterEngineSendPlatformMessageResponse(st->engine, msg->response_handle, &status, 1);
    }
    return;
  }
  if (msg->response_handle && st->engine) {
    FlutterEngineSendPlatformMessageResponse(st->engine, msg->response_handle, nullptr, 0);
  }
}

void OnLogMessage(const char* tag, const char* message, void* /*user_data*/) {
  if (!message) return;
  std::fprintf(stderr, "[%s] %s\n", tag ? tag : "flutter", message);
  std::fflush(stderr);
}

// ============================================================================
// Mobile-Identical GLSL GPU Shader + 2-FBO Ping-Pong Post-FX Pipe
// (`--gpu-shader-pipe`)
// ============================================================================
// Exact C++/GLES3 port of Android `OnDeviceVideoBurner.kt` (`Tex2DQuadRenderer`
// + `PingPongPostFx`), running all 25 GPU Pixel Shaders, all 8 Multi-Pass Blur/
// Bloom/Halation/Chromatic Post-FX, and all 16 Pro Color Grade parameters on
// Colab's NVIDIA Tesla T4 GPU (or Mesa llvmpipe in CI tests) at 100+ FPS!

struct GpuFxFrameParams {
  float time_sec;
  float shader_fx;
  float fx_intensity;
  float post_fx_mode;
  float post_fx_int;
  float dim_alpha;
  float brightness;
  float contrast;
  float saturation;
  float warmth;
  float fade;
  float vignette;
  float highlights;
  float shadows;
  float clarity;
  float vibrance;
  float sharpen;
  float grain;
  float hue_shift_rad;
  float tint;
  float skin_smooth;
  float wheel_lift_r;
  float wheel_lift_g;
  float wheel_lift_b;
  float wheel_gain_r;
  float wheel_gain_g;
  float wheel_gain_b;
  float bg_scale_x;
  float bg_scale_y;
  float bg_shift_x;
  float bg_shift_y;
  float bg_rot_rad;
  float bg_alpha;
  float bg_skew_x;
};
static_assert(sizeof(GpuFxFrameParams) == 34 * sizeof(float), "GpuFxFrameParams size mismatch");

static GLuint CompileGlShader(GLenum type, const char* src) {
  GLuint sh = glCreateShader(type);
  glShaderSource(sh, 1, &src, nullptr);
  glCompileShader(sh);
  GLint ok = 0;
  glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
  if (!ok) {
    char log[1024] = {};
    glGetShaderInfoLog(sh, sizeof(log) - 1, nullptr, log);
    std::fprintf(stderr, "[SinhalaGpuPipe] Shader compile error: %s\n", log);
    glDeleteShader(sh);
    return 0;
  }
  return sh;
}

static GLuint LinkGlProgram(const char* vs_src, const char* fs_src) {
  GLuint vs = CompileGlShader(GL_VERTEX_SHADER, vs_src);
  GLuint fs = CompileGlShader(GL_FRAGMENT_SHADER, fs_src);
  if (!vs || !fs) {
    if (vs) glDeleteShader(vs);
    if (fs) glDeleteShader(fs);
    return 0;
  }
  GLuint prog = glCreateProgram();
  glAttachShader(prog, vs);
  glAttachShader(prog, fs);
  glLinkProgram(prog);
  GLint ok = 0;
  glGetProgramiv(prog, GL_LINK_STATUS, &ok);
  glDeleteShader(vs);
  glDeleteShader(fs);
  if (!ok) {
    char log[1024] = {};
    glGetProgramInfoLog(prog, sizeof(log) - 1, nullptr, log);
    std::fprintf(stderr, "[SinhalaGpuPipe] Program link error: %s\n", log);
    glDeleteProgram(prog);
    return 0;
  }
  return prog;
}

static bool CreateFboTarget(int w, int h, GLuint& out_fbo, GLuint& out_tex) {
  glGenTextures(1, &out_tex);
  glBindTexture(GL_TEXTURE_2D, out_tex);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glBindTexture(GL_TEXTURE_2D, 0);

  glGenFramebuffers(1, &out_fbo);
  glBindFramebuffer(GL_FRAMEBUFFER, out_fbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, out_tex, 0);
  GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
  glBindFramebuffer(GL_FRAMEBUFFER, 0);
  if (status != GL_FRAMEBUFFER_COMPLETE) {
    std::fprintf(stderr, "[SinhalaGpuPipe] Incomplete FBO (%dx%d): 0x%x\n", w, h, status);
    return false;
  }
  return true;
}

static bool ReadExactFile(FILE* fp, void* buf, size_t nbytes) {
  uint8_t* p = static_cast<uint8_t*>(buf);
  size_t got = 0;
  while (got < nbytes) {
    size_t r = std::fread(p + got, 1, nbytes - got, fp);
    if (r == 0) return false;
    got += r;
  }
  return true;
}

static bool WriteExactFile(FILE* fp, const void* buf, size_t nbytes) {
  const uint8_t* p = static_cast<const uint8_t*>(buf);
  size_t sent = 0;
  while (sent < nbytes) {
    size_t w = std::fwrite(p + sent, 1, nbytes - sent, fp);
    if (w == 0) return false;
    sent += w;
  }
  return true;
}

  // Exact OnDeviceVideoBurner.kt Shader A (Tex2DQuadRenderer: 25 GPU FX + 16-param Pro Grade + BgTransform)
static const char* kPrimaryVs = R"GLSL(
    attribute vec4 aPosition;
    attribute vec2 aTexCoord;
    uniform vec4 uBgScaleShift;
    uniform float uBgRotRad;
    uniform vec2 uBgAspect;
    uniform vec2 uBgAlphaSkew;
    varying vec2 vTexCoord;
    varying vec2 vScreenUv;
    void main() {
      vec2 sc = vec2(aPosition.x * uBgScaleShift.x, aPosition.y * uBgScaleShift.y);
      sc.x += (-uBgAlphaSkew.y) * sc.y * (uBgAspect.y / max(uBgAspect.x, 0.001));
      vec2 phys = sc * uBgAspect;
      float c = cos(uBgRotRad);
      float s = sin(uBgRotRad);
      vec2 rt = vec2(phys.x * c - phys.y * s, phys.x * s + phys.y * c) / max(uBgAspect, vec2(0.001));
      gl_Position = vec4(rt + uBgScaleShift.zw, aPosition.z, 1.0);
      vTexCoord = aTexCoord;
      vScreenUv = gl_Position.xy * 0.5 + 0.5;
    }
  )GLSL";

static const char* kPrimaryFs = R"GLSL(
    precision highp float;
    varying vec2 vTexCoord;
    varying vec2 vScreenUv;
    uniform sampler2D sTexture;
    uniform float uDimAlpha;
    uniform float uFragAlpha;
    uniform float uBrightness;
    uniform float uContrast;
    uniform float uSaturation;
    uniform float uWarmth;
    uniform float uFade;
    uniform float uVignette;
    uniform vec2 uAspect;
    uniform float uShaderFx;
    uniform float uFxIntensity;
    uniform float uFxTime;
    uniform vec4 uProTone;
    uniform vec4 uProDetail;
    uniform vec3 uWheelLift;
    uniform vec3 uWheelGain;
    uniform float uSkinSmooth;

    float capcutShadow2(float x, float a) {
      float c = clamp(x, 0.0001, 1.0);
      float x2 = c * c;
      return clamp(pow(c, a) + (a - 1.0) * (x2 - x2 * c), 0.0, 1.0);
    }
    float capcutHighlight2(float x, float a) {
      float t = clamp(1.0 - x, 0.0001, 1.0);
      float t2 = t * t;
      return clamp(1.0 - pow(t, a) - (a - 1.0) * (t2 - t2 * t), 0.0, 1.0);
    }
    float capcutGrain2(vec2 uv, float seed) {
      vec3 xyz = vec3(uv * 933.19, seed * 93.31);
      xyz = fract(xyz * 0.1031) + seed;
      xyz += dot(xyz, xyz.yzx + 33.33);
      return fract((xyz.x + xyz.y) * xyz.z) - 0.5;
    }
    vec3 uncharted2Tone2(vec3 x) {
      return ((x * (0.15 * x + 0.05) + 0.004) / (x * (0.15 * x + 0.50) + 0.06)) - 0.066667;
    }
    vec3 capcutPolarVortex2(vec2 uv, vec2 asp, float t) {
      vec2 p = (uv - 0.5) * asp;
      float a = atan(p.y, p.x);
      float r = length(p) * 1.85;
      float sh = abs(0.35 * sin(a * 3.0 + t + 0.4)) * sin(a * 6.0 - t - 0.2)
               + abs(0.20 * sin(a * 3.0 + t + 0.5)) * cos(a * 12.0 - t - 0.5);
      vec3 col = mix(mix(vec3(0.92, 0.28, 0.60), vec3(0.04, 0.72, 0.85), clamp(r, 0.0, 1.0)),
                     vec3(0.66, 0.33, 0.96), 0.5 + 0.5 * sin(a * 3.0 + t));
      return col * clamp((1.0 - smoothstep(sh, sh + 0.75, r)) * 0.85, 0.0, 1.0);
    }
    vec3 applyHueShift2(vec3 col, float rad) {
      float cosA = cos(rad);
      float sinA = sin(rad);
      float lumR = 0.2126;
      float lumG = 0.7152;
      float lumB = 0.0722;
      mat3 hMat = mat3(
        lumR + cosA * (1.0 - lumR) + sinA * (-lumR),
        lumR + cosA * (-lumR) + sinA * 0.143,
        lumR + cosA * (-lumR) + sinA * (-(1.0 - lumR)),
        lumG + cosA * (-lumG) + sinA * (-lumG),
        lumG + cosA * (1.0 - lumG) + sinA * 0.140,
        lumG + cosA * (-lumG) + sinA * lumG,
        lumB + cosA * (-lumB) + sinA * (1.0 - lumB),
        lumB + cosA * (-lumB) + sinA * (-0.283),
        lumB + cosA * (1.0 - lumB) + sinA * lumB
      );
      return hMat * col;
    }
    vec2 applyWarpUv2D(vec2 uv, vec2 asp, float fx, float k, float t) {
      vec2 p = uv - 0.5;
      vec2 pa = p * asp;
      if (fx > 0.5 && fx < 1.5) {
        float dist = length(pa);
        uv += (normalize(pa + vec2(0.0001)) * sin(dist * 28.0 - t * 5.0) * 0.018 * k) / asp;
      } else if (fx > 1.5 && fx < 2.5) {
        float r = length(pa);
        uv = 0.5 + p / max(1.0 + (r * r) * (0.95 * k), 0.35);
      } else if (fx > 2.5 && fx < 3.5) {
        float ang = atan(pa.y, pa.x) + t * 0.35;
        float rad = length(pa);
        float sector = 1.0471975;
        ang = abs(mod(ang, sector) - sector * 0.5);
        uv = mix(uv, 0.5 + (vec2(cos(ang), sin(ang)) * rad) / asp, clamp(k * 1.15, 0.0, 1.0));
      } else if (fx > 3.5 && fx < 4.5) {
        float rad = length(pa);
        float twist = (0.55 - min(rad, 0.55)) * 4.5 * k * (0.7 + 0.3 * sin(t * 1.8));
        float s = sin(twist);
        float c = cos(twist);
        uv = 0.5 + vec2(pa.x * c - pa.y * s, pa.x * s + pa.y * c) / asp;
      } else if (fx > 4.5 && fx < 5.5) {
        uv.x += sin(uv.y * 36.0 - t * 6.5) * 0.010 * k;
        uv.y += cos(uv.x * 24.0 - t * 4.5) * 0.005 * k;
      } else if (fx > 5.5 && fx < 6.5) {
        vec2 cells = mix(140.0, 44.0, k) * asp;
        uv = (floor(uv * cells) + 0.5) / cells;
      } else if (fx > 7.5 && fx < 8.5) {
        float r2 = dot(pa, pa);
        uv = 0.5 + p * (1.0 + r2 * 0.26 * k);
      } else if (fx > 10.5 && fx < 11.5) {
        float beat = fract(t * 2.0);
        float sc = 1.0 + 0.16 * k * pow(1.0 - beat, 3.0);
        uv = 0.5 + p / sc;
      } else if (fx > 11.5 && fx < 12.5) {
        float sc = 1.0 + 0.06 * k;
        vec2 sh = vec2(
          (sin(t * 7.3) * 0.6 + cos(t * 13.1) * 0.4) * 0.022 * k,
          (cos(t * 6.1) * 0.6 + sin(t * 11.7) * 0.4) * 0.018 * k
        );
        float rot = -sin(t * 4.9) * 0.022 * k;
        float s = sin(rot);
        float c = cos(rot);
        vec2 dp = (p - sh) * asp;
        uv = 0.5 + vec2(dp.x * c - dp.y * s, dp.x * s + dp.y * c) / (sc * asp);
      } else if (fx > 12.5 && fx < 13.5) {
        float sc = 1.0 + 0.025 * k;
        uv = 0.5 + (p - vec2(sin(t * 14.0) * 0.006 * k, cos(t * 18.0) * 0.008 * k)) / sc;
      } else if (fx > 17.5 && fx < 18.5) {
        float tiles = (k > 0.65) ? 3.0 : 2.0;
        vec2 m = mod(uv * tiles, 2.0);
        uv = 1.0 - abs(m - 1.0);
      } else if (fx > 19.5 && fx < 20.5) {
        float sc = mix(10.0, 22.0, k);
        vec2 r = vec2(1.0, 1.73205);
        vec2 h = r * 0.5;
        vec2 pScaled = (uv * asp) * sc;
        vec2 a = mod(pScaled, r) - h;
        vec2 b = mod(pScaled - h, r) - h;
        vec2 gv = (dot(a, a) < dot(b, b)) ? a : b;
        vec2 cellUv = ((pScaled - gv) + gv * 0.25) / (sc * asp);
        uv = mix(uv, cellUv, clamp(k * 0.9, 0.0, 0.92));
      } else if (fx > 20.5 && fx < 21.5) {
        vec2 cells = mix(96.0, 22.0, k) * asp;
        uv = (floor(uv * cells) + 0.5) / cells;
      }
      return clamp(uv, 0.001, 0.999);
    }

    vec3 sampleDimmed(vec2 uv) {
      return texture2D(sTexture, clamp(uv, 0.001, 0.999)).rgb * (1.0 - uDimAlpha);
    }

    void main() {
      vec2 uv = (uShaderFx > 0.5) ? applyWarpUv2D(vTexCoord, uAspect, uShaderFx, uFxIntensity, uFxTime) : vTexCoord;
      vec3 rgb = sampleDimmed(uv);

      if (uProDetail.x > 0.01) {
        vec2 px = vec2(0.0014, 0.0014) / uAspect;
        vec3 blur4 = (
          sampleDimmed(uv + vec2(px.x, 0.0)) +
          sampleDimmed(uv - vec2(px.x, 0.0)) +
          sampleDimmed(uv + vec2(0.0, px.y)) +
          sampleDimmed(uv - vec2(0.0, px.y))
        ) * 0.25;
        float dLum = clamp(dot(rgb - blur4, vec3(0.299, 0.587, 0.114)), -0.18, 0.18);
        rgb = clamp(rgb + vec3(dLum * uProDetail.x * 1.65), 0.0, 1.0);
      }
      if (uSkinSmooth > 0.01) {
        vec2 px = vec2(0.0032, 0.0032) / uAspect;
        vec3 avg = (
          sampleDimmed(uv + vec2(px.x, px.y)) +
          sampleDimmed(uv + vec2(-px.x, px.y)) +
          sampleDimmed(uv + vec2(px.x, -px.y)) +
          sampleDimmed(uv + vec2(-px.x, -px.y))
        ) * 0.25;
        float edgeW = exp(-dot(rgb - avg, rgb - avg) * 42.0);
        float isSkin = smoothstep(0.02, 0.14, rgb.r - rgb.b) * smoothstep(0.18, 0.38, rgb.r);
        rgb = mix(rgb, avg, uSkinSmooth * 0.65 * edgeW * (0.35 + 0.65 * isSkin));
      }
      if (uShaderFx > 6.5 && uShaderFx < 7.5) {
        vec2 d = vec2(0.0035, 0.0035) / uAspect;
        vec3 cR = sampleDimmed(uv + vec2(d.x, 0.0));
        vec3 cL = sampleDimmed(uv - vec2(d.x, 0.0));
        vec3 cU = sampleDimmed(uv + vec2(0.0, d.y));
        vec3 cD = sampleDimmed(uv - vec2(0.0, d.y));
        float edge = clamp((length(cR - cL) + length(cU - cD)) * 2.8, 0.0, 1.0);
        vec3 neon = mix(vec3(0.0, 0.9, 1.0), vec3(1.0, 0.0, 0.85), uv.x);
        rgb = mix(rgb, rgb * 0.35 + neon * edge * 1.45, uFxIntensity);
      } else if (uShaderFx > 8.5 && uShaderFx < 9.5) {
        float sh = 0.018 * uFxIntensity * (0.5 + 0.5 * sin(uv.y * 42.0 + uFxTime * 9.0));
        rgb = vec3(
          sampleDimmed(uv + vec2(sh, 0.0)).r,
          rgb.g,
          sampleDimmed(uv - vec2(sh, 0.0)).b
        );
      } else if (uShaderFx > 14.5 && uShaderFx < 15.5) {
        float burst = pow(0.5 + 0.5 * sin(uFxTime * 3.8), 3.0);
        float stepX = 0.012 * uFxIntensity * (0.35 + 0.65 * burst);
        rgb = rgb * 0.30
            + sampleDimmed(uv + vec2(stepX, 0.0)) * 0.20
            + sampleDimmed(uv - vec2(stepX, 0.0)) * 0.20
            + sampleDimmed(uv + vec2(stepX * 2.0, 0.0)) * 0.15
            + sampleDimmed(uv - vec2(stepX * 2.0, 0.0)) * 0.15;
      } else if (uShaderFx > 18.5 && uShaderFx < 19.5) {
        vec3 vortex = capcutPolarVortex2(uv, uAspect, uFxTime * 1.1) * (0.65 * uFxIntensity);
        rgb = 1.0 - (1.0 - rgb) * (1.0 - vortex);
      } else if (uShaderFx > 22.5 && uShaderFx < 23.5) {
        vec3 hdr = uncharted2Tone2(rgb * (1.55 + 0.65 * uFxIntensity)) / uncharted2Tone2(vec3(1.85));
        rgb = mix(rgb, clamp(hdr, 0.0, 1.0), uFxIntensity * 0.85);
      } else if (uShaderFx > 23.5 && uShaderFx < 24.5) {
        vec2 lightPos = vec2(0.5 + 0.35 * cos(uFxTime * 0.85), 0.36 + 0.18 * sin(uFxTime * 0.65));
        float d = length((uv - lightPos) * uAspect);
        float spot = exp(-d * d * 2.6) * uFxIntensity;
        rgb = clamp(rgb * (0.85 + 0.45 * spot) + vec3(1.0, 0.84, 0.62) * (0.22 * spot), 0.0, 1.0);
      } else if (uShaderFx > 24.5 && uShaderFx < 25.5) {
        float l = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
        float d = length((uv - 0.5) * uAspect);
        float mask = smoothstep(0.24, 0.62, d) * uFxIntensity;
        rgb = mix(rgb, vec3(l) * 0.92, mask);
      }

      if (abs(uProTone.x) > 0.01 || abs(uProTone.y) > 0.01) {
        float hExp = exp(uProTone.x * 0.72);
        float sExp = exp(-uProTone.y * 0.72);
        rgb = vec3(
          capcutShadow2(capcutHighlight2(rgb.r, hExp), sExp),
          capcutShadow2(capcutHighlight2(rgb.g, hExp), sExp),
          capcutShadow2(capcutHighlight2(rgb.b, hExp), sExp)
        );
      }
      float lum = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
      float maxC = max(rgb.r, max(rgb.g, rgb.b));
      float minC = min(rgb.r, min(rgb.g, rgb.b));
      float effSat = clamp(uSaturation + uProTone.w * (1.0 - (maxC - minC)) * 0.85, 0.0, 2.5);
      vec3 sat = mix(vec3(lum), rgb, effSat);
      float effContrast = clamp(uContrast + uProTone.z * 0.16, 0.5, 2.1);
      float scaleFade = 1.0 - uFade;
      vec3 gain = vec3(
        1.0 + uWarmth * 0.22 + uProDetail.w * 0.14,
        1.0 + uWarmth * 0.04 - uProDetail.w * 0.16,
        1.0 - uWarmth * 0.22 + uProDetail.w * 0.12
      ) * effContrast * scaleFade * uWheelGain;
      vec3 offset = vec3((0.5 * (1.0 - effContrast) + uBrightness) * scaleFade + uFade * 0.5) + uWheelLift * scaleFade;
      rgb = clamp(sat * gain + offset, 0.0, 1.0);
      if (abs(uProDetail.z) > 0.008) {
        rgb = clamp(applyHueShift2(rgb, uProDetail.z), 0.0, 1.0);
      }
      if (uShaderFx > 9.5 && uShaderFx < 10.5) {
        float l = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
        vec3 duo = mix(vec3(0.08, 0.03, 0.28), mix(vec3(1.0, 0.05, 0.72), vec3(0.0, 0.92, 1.0), l), l);
        rgb = mix(rgb, duo, uFxIntensity * 0.78);
      } else if (uShaderFx > 13.5 && uShaderFx < 14.5) {
        float flick = 1.0 + sin(uFxTime * 23.0) * 0.06 * uFxIntensity;
        vec3 sep = vec3(
          dot(rgb, vec3(0.393, 0.769, 0.189)),
          dot(rgb, vec3(0.349, 0.686, 0.168)),
          dot(rgb, vec3(0.272, 0.534, 0.131))
        );
        rgb = clamp(mix(rgb, sep, uFxIntensity) * flick, 0.0, 1.0);
      }
      if (uProDetail.y > 0.01) {
        rgb = clamp(rgb + vec3(capcutGrain2(vScreenUv, fract(uFxTime * 13.7)) * uProDetail.y * 0.24), 0.0, 1.0);
      }
      if (uVignette > 0.005) {
        float dist = length((vScreenUv - 0.5) * uAspect) / 0.92;
        float vig = clamp((dist - 0.42) / 0.58, 0.0, 1.0);
        rgb *= (1.0 - vig * clamp(uVignette * 0.85, 0.0, 0.9));
      }
      gl_FragColor = vec4(clamp(rgb, 0.0, 1.0) * uFragAlpha, 1.0);
    }
  )GLSL";

static const char* kSimpleVs = R"GLSL(
    attribute vec4 aPosition;
    attribute vec2 aTexCoord;
    varying vec2 vTexCoord;
    void main() {
      gl_Position = aPosition;
      vTexCoord = aTexCoord;
    }
  )GLSL";

static const char* kBlurFs = R"GLSL(
    precision highp float;
    varying vec2 vTexCoord;
    uniform sampler2D sTexture;
    uniform vec2 uTexelStep;
    uniform float uThreshold;
    vec3 sampleFiltered(vec2 uv) {
      vec3 c = texture2D(sTexture, clamp(uv, 0.001, 0.999)).rgb;
      if (uThreshold > 0.001) {
        float lum = dot(c, vec3(0.299, 0.587, 0.114));
        float soft = smoothstep(uThreshold - 0.12, uThreshold + 0.20, lum);
        return c * soft;
      }
      return c;
    }
    void main() {
      vec3 sum = sampleFiltered(vTexCoord) * 0.227027;
      sum += sampleFiltered(vTexCoord + uTexelStep * 1.384615) * 0.316216;
      sum += sampleFiltered(vTexCoord - uTexelStep * 1.384615) * 0.316216;
      sum += sampleFiltered(vTexCoord + uTexelStep * 3.230769) * 0.070270;
      sum += sampleFiltered(vTexCoord - uTexelStep * 3.230769) * 0.070270;
      gl_FragColor = vec4(sum, 1.0);
    }
  )GLSL";

static const char* kCompFs = R"GLSL(
    precision highp float;
    varying vec2 vTexCoord;
    uniform sampler2D sSceneTex;
    uniform sampler2D sBlurTex;
    uniform float uMode;
    uniform float uIntensity;
    uniform float uTime;
    vec3 screenBlend(vec3 base, vec3 glow) {
      return 1.0 - (1.0 - clamp(base, 0.0, 1.0)) * (1.0 - clamp(glow, 0.0, 1.0));
    }
    void main() {
      vec3 base = texture2D(sSceneTex, vTexCoord).rgb;
      vec3 blur = texture2D(sBlurTex, vTexCoord).rgb;
      float k = clamp(uIntensity, 0.0, 1.0);
      vec3 outRgb = base;
      if (uMode > 0.5 && uMode < 1.5) {
        vec3 halation = blur * vec3(1.22, 0.56, 0.30) * (0.62 * k);
        vec3 softBloom = blur * (0.28 * k);
        outRgb = screenBlend(base, halation + softBloom);
      } else if (uMode >= 1.5 && uMode < 2.5) {
        vec3 glow = blur * vec3(1.06, 1.02, 0.96) * (0.58 * k);
        outRgb = screenBlend(base, glow);
      } else if (uMode >= 2.5 && uMode < 3.5) {
        vec3 flareTint = mix(vec3(0.76, 0.94, 1.24), vec3(1.18, 0.94, 0.72), 0.30 + 0.20 * sin(uTime * 1.4));
        outRgb = screenBlend(base, blur * flareTint * (0.72 * k));
      } else if (uMode >= 3.5 && uMode < 4.5) {
        vec2 d = vTexCoord - vec2(0.5);
        float edgeMask = smoothstep(0.16, 0.66, length(d)) * (0.72 * k);
        vec3 bokehMix = mix(base, blur, edgeMask);
        outRgb = screenBlend(bokehMix, blur * (0.16 * k));
      } else if (uMode >= 4.5 && uMode < 5.5) {
        vec2 dir = vTexCoord - vec2(0.5);
        float pulse = 0.65 + 0.35 * abs(sin(uTime * 6.28318));
        float stepAmt = 0.022 * k * pulse;
        vec3 acc = base * 0.42;
        acc += texture2D(sSceneTex, clamp(vTexCoord - dir * stepAmt, 0.001, 0.999)).rgb * 0.24;
        acc += texture2D(sSceneTex, clamp(vTexCoord - dir * (stepAmt * 2.0), 0.001, 0.999)).rgb * 0.16;
        acc += texture2D(sSceneTex, clamp(vTexCoord - dir * (stepAmt * 3.0), 0.001, 0.999)).rgb * 0.11;
        acc += texture2D(sSceneTex, clamp(vTexCoord - dir * (stepAmt * 4.0), 0.001, 0.999)).rgb * 0.07;
        outRgb = screenBlend(acc, blur * (0.26 * k));
      } else if (uMode >= 5.5 && uMode < 6.5) {
        vec2 dir = vTexCoord - vec2(0.5);
        float beat = 0.5 + 0.5 * sin(uTime * 10.0);
        vec2 shift = dir * (0.014 * k * (0.55 + 0.45 * beat));
        float r = texture2D(sSceneTex, clamp(vTexCoord + shift, 0.001, 0.999)).r;
        float g = base.g;
        float b = texture2D(sSceneTex, clamp(vTexCoord - shift, 0.001, 0.999)).b;
        vec3 splitRgb = vec3(r, g, b);
        outRgb = screenBlend(splitRgb, blur * vec3(0.92, 1.04, 1.20) * (0.45 * k));
      } else if (uMode >= 6.5 && uMode < 7.5) {
        vec2 p = vTexCoord - vec2(0.5);
        float angStep = 0.045 * k * (0.7 + 0.3 * sin(uTime * 2.4));
        vec3 acc = base * 0.28;
        for (int i = 1; i <= 3; i++) {
          float a = angStep * float(i);
          float c = cos(a); float s = sin(a);
          vec2 uvP = vec2(0.5) + vec2(p.x * c - p.y * s, p.x * s + p.y * c);
          vec2 uvN = vec2(0.5) + vec2(p.x * c + p.y * s, -p.x * s + p.y * c);
          acc += texture2D(sSceneTex, clamp(uvP, 0.001, 0.999)).rgb * 0.12;
          acc += texture2D(sSceneTex, clamp(uvN, 0.001, 0.999)).rgb * 0.12;
        }
        outRgb = mix(acc, blur, 0.18 * k);
      } else if (uMode >= 7.5) {
        outRgb = mix(base, blur, clamp(0.18 + 0.82 * k, 0.0, 1.0));
      }
      gl_FragColor = vec4(clamp(outRgb, 0.0, 1.0), 1.0);
    }
  )GLSL";

static const char* kBlitFs = R"GLSL(
    precision mediump float;
    varying vec2 vTexCoord;
    uniform sampler2D sTex;
    void main() {
      gl_FragColor = vec4(texture2D(sTex, vTexCoord).rgb, 1.0);
    }
  )GLSL";

static const char* kOverlayPremulFs = R"GLSL(
    precision mediump float;
    varying vec2 vTexCoord;
    uniform sampler2D sTex;
    void main() {
      gl_FragColor = texture2D(sTex, vTexCoord);
    }
  )GLSL";

static const char* kStraightRgbaFlipFs = R"GLSL(
    precision highp float;
    varying vec2 vTexCoord;
    uniform sampler2D sTex;
    void main() {
      vec4 c = texture2D(sTex, vTexCoord);
      if (c.a <= 0.001) {
        gl_FragColor = vec4(0.0, 0.0, 0.0, 0.0);
      } else {
        gl_FragColor = vec4(clamp(c.rgb / c.a, 0.0, 1.0), c.a);
      }
    }
  )GLSL";

// Single-pass combined ITU-R BT.709 limited-range (16..235 / 16..240) packed NV12 shader!
// Writes Y plane (rows 0..H-1) and interleaved UV plane (rows H..3*H/2-1) into ONE single
// `(W/4) x (3*H/2)` RGBA8 FBO so the entire 3.1 MB NV12 frame downloads in ONE `glReadPixels` DMA!
// `uVRange = (v_min, v_span)` crops out the hidden 4-row Frame-ID tag strip when reading `st.color_tex`.
static const char* kNv12PackedFs = R"GLSL(
    precision highp float;
    uniform sampler2D sTex;
    uniform vec2 uSize;
    uniform vec2 uVRange;
    float rgbToY709(vec3 rgb) {
      return clamp(16.0 / 255.0 + dot(rgb, vec3(0.18258588, 0.61423059, 0.06200706)), 16.0 / 255.0, 235.0 / 255.0);
    }
    vec2 rgbToUv709(vec3 rgb) {
      float u = 128.0 / 255.0 + dot(rgb, vec3(-0.10064373, -0.33857195, 0.43921569));
      float v = 128.0 / 255.0 + dot(rgb, vec3(0.43921569, -0.39894216, -0.04027353));
      return clamp(vec2(u, v), 16.0 / 255.0, 240.0 / 255.0);
    }
    void main() {
      float qx = floor(gl_FragCoord.x);
      float py = floor(gl_FragCoord.y);
      float bx = qx * 4.0;
      if (py < uSize.y) {
        float v = uVRange.x + (1.0 - (py + 0.5) / uSize.y) * uVRange.y;
        float y0 = rgbToY709(texture2D(sTex, vec2((bx + 0.5) / uSize.x, v)).rgb);
        float y1 = rgbToY709(texture2D(sTex, vec2((bx + 1.5) / uSize.x, v)).rgb);
        float y2 = rgbToY709(texture2D(sTex, vec2((bx + 2.5) / uSize.x, v)).rgb);
        float y3 = rgbToY709(texture2D(sTex, vec2((bx + 3.5) / uSize.x, v)).rgb);
        gl_FragColor = vec4(y0, y1, y2, y3);
      } else {
        float uvy = py - uSize.y;
        float v = uVRange.x + (1.0 - (uvy * 2.0 + 1.0) / uSize.y) * uVRange.y;
        vec2 uv0 = rgbToUv709(texture2D(sTex, vec2((bx + 1.0) / uSize.x, v)).rgb);
        vec2 uv1 = rgbToUv709(texture2D(sTex, vec2((bx + 3.0) / uSize.x, v)).rgb);
        gl_FragColor = vec4(uv0.x, uv0.y, uv1.x, uv1.y);
      }
    }
  )GLSL";

static int RunGpuShaderPipe(
    EmbedderState& st,
    int out_w,
    int out_h,
    int total_frames,
    const std::string& fx_frames_path,
    const std::string& in_path,
    const std::string& bg_slides_path,
    const std::string& out_path) {
  if (!eglMakeCurrent(st.display, st.main_surface, st.main_surface, st.main_ctx)) {
    std::fprintf(stderr, "[SinhalaGpuPipe] eglMakeCurrent failed.\n");
    return 51;
  }

  // Load per-frame 136-byte FX table (falls back to identity if omitted)
  std::vector<GpuFxFrameParams> fx_table;
  if (!fx_frames_path.empty()) {
    std::ifstream fx_in(fx_frames_path, std::ios::binary | std::ios::ate);
    if (!fx_in) {
      std::fprintf(stderr, "[SinhalaGpuPipe] Cannot open fx-frames file: %s\n", fx_frames_path.c_str());
      return 52;
    }
    std::streamsize sz = fx_in.tellg();
    fx_in.seekg(0, std::ios::beg);
    size_t count = static_cast<size_t>(sz) / sizeof(GpuFxFrameParams);
    if (count > 0) {
      fx_table.resize(count);
      fx_in.read(reinterpret_cast<char*>(fx_table.data()), static_cast<std::streamsize>(count * sizeof(GpuFxFrameParams)));
    }
  }
  if (fx_table.empty()) {
    GpuFxFrameParams def = {};
    def.contrast = 1.0f;
    def.saturation = 1.0f;
    def.wheel_gain_r = def.wheel_gain_g = def.wheel_gain_b = 1.0f;
    def.bg_scale_x = def.bg_scale_y = def.bg_alpha = 1.0f;
    fx_table.push_back(def);
  }

  // Optional static/slideshow raw RGBA slide file list (zero FFmpeg decode overhead!)
  std::vector<std::string> slide_paths;
  if (!bg_slides_path.empty()) {
    std::ifstream sl_in(bg_slides_path);
    std::string line;
    while (std::getline(sl_in, line)) {
      while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
      if (!line.empty()) slide_paths.push_back(line);
    }
    if (slide_paths.empty()) {
      std::fprintf(stderr, "[SinhalaGpuPipe] Empty bg-slides list: %s\n", bg_slides_path.c_str());
      return 53;
    }
  }

  GLuint prim_prog = LinkGlProgram(kPrimaryVs, kPrimaryFs);
  GLuint blur_prog = LinkGlProgram(kSimpleVs, kBlurFs);
  GLuint comp_prog = LinkGlProgram(kSimpleVs, kCompFs);
  GLuint blit_prog = LinkGlProgram(kSimpleVs, kBlitFs);
  if (!prim_prog || !blur_prog || !comp_prog || !blit_prog) {
    return 54;
  }

  const int blur_w = std::max(64, out_w / 2);
  const int blur_h = std::max(64, out_h / 2);
  GLuint scene_fbo = 0, scene_tex = 0;
  GLuint post_fbo = 0, post_tex = 0;
  GLuint out_fbo = 0, out_tex = 0;
  GLuint blur_fbo_a = 0, blur_tex_a = 0;
  GLuint blur_fbo_b = 0, blur_tex_b = 0;
  if (!CreateFboTarget(out_w, out_h, scene_fbo, scene_tex) ||
      !CreateFboTarget(out_w, out_h, post_fbo, post_tex) ||
      !CreateFboTarget(out_w, out_h, out_fbo, out_tex) ||
      !CreateFboTarget(blur_w, blur_h, blur_fbo_a, blur_tex_a) ||
      !CreateFboTarget(blur_w, blur_h, blur_fbo_b, blur_tex_b)) {
    return 55;
  }

  GLuint src_tex = 0;
  glGenTextures(1, &src_tex);
  glBindTexture(GL_TEXTURE_2D, src_tex);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, out_w, out_h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
  glBindTexture(GL_TEXTURE_2D, 0);

  // Quad vertices: top-to-bottom texture upload (v=0 at top, v=1 at bottom)
  // -> quad_verts puts v=0 at FBO y=+1 (Android orientation!)
  // -> fbo_verts preserves FBO orientation (v=1 at FBO y=+1)
  const float quad_verts[16] = {
      -1.0f, -1.0f, 0.0f, 1.0f,
       1.0f, -1.0f, 1.0f, 1.0f,
      -1.0f,  1.0f, 0.0f, 0.0f,
       1.0f,  1.0f, 1.0f, 0.0f,
  };
  const float fbo_verts[16] = {
      -1.0f, -1.0f, 0.0f, 0.0f,
       1.0f, -1.0f, 1.0f, 0.0f,
      -1.0f,  1.0f, 0.0f, 1.0f,
       1.0f,  1.0f, 1.0f, 1.0f,
  };

  // Cache uniform & attrib locations
  GLint p_aPos = glGetAttribLocation(prim_prog, "aPosition");
  GLint p_aTex = glGetAttribLocation(prim_prog, "aTexCoord");
  GLint p_uTex = glGetUniformLocation(prim_prog, "sTexture");
  GLint p_uDim = glGetUniformLocation(prim_prog, "uDimAlpha");
  GLint p_uFragAlpha = glGetUniformLocation(prim_prog, "uFragAlpha");
  GLint p_uBrightness = glGetUniformLocation(prim_prog, "uBrightness");
  GLint p_uContrast = glGetUniformLocation(prim_prog, "uContrast");
  GLint p_uSaturation = glGetUniformLocation(prim_prog, "uSaturation");
  GLint p_uWarmth = glGetUniformLocation(prim_prog, "uWarmth");
  GLint p_uFade = glGetUniformLocation(prim_prog, "uFade");
  GLint p_uVignette = glGetUniformLocation(prim_prog, "uVignette");
  GLint p_uAspect = glGetUniformLocation(prim_prog, "uAspect");
  GLint p_uShaderFx = glGetUniformLocation(prim_prog, "uShaderFx");
  GLint p_uFxInt = glGetUniformLocation(prim_prog, "uFxIntensity");
  GLint p_uFxTime = glGetUniformLocation(prim_prog, "uFxTime");
  GLint p_uProTone = glGetUniformLocation(prim_prog, "uProTone");
  GLint p_uProDetail = glGetUniformLocation(prim_prog, "uProDetail");
  GLint p_uWheelLift = glGetUniformLocation(prim_prog, "uWheelLift");
  GLint p_uWheelGain = glGetUniformLocation(prim_prog, "uWheelGain");
  GLint p_uSkinSmooth = glGetUniformLocation(prim_prog, "uSkinSmooth");
  GLint p_uBgScaleShift = glGetUniformLocation(prim_prog, "uBgScaleShift");
  GLint p_uBgRotRad = glGetUniformLocation(prim_prog, "uBgRotRad");
  GLint p_uBgAspect = glGetUniformLocation(prim_prog, "uBgAspect");
  GLint p_uBgAlphaSkew = glGetUniformLocation(prim_prog, "uBgAlphaSkew");

  GLint b_aPos = glGetAttribLocation(blur_prog, "aPosition");
  GLint b_aTex = glGetAttribLocation(blur_prog, "aTexCoord");
  GLint b_uTex = glGetUniformLocation(blur_prog, "sTexture");
  GLint b_uStep = glGetUniformLocation(blur_prog, "uTexelStep");
  GLint b_uThresh = glGetUniformLocation(blur_prog, "uThreshold");

  GLint c_aPos = glGetAttribLocation(comp_prog, "aPosition");
  GLint c_aTex = glGetAttribLocation(comp_prog, "aTexCoord");
  GLint c_uScene = glGetUniformLocation(comp_prog, "sSceneTex");
  GLint c_uBlur = glGetUniformLocation(comp_prog, "sBlurTex");
  GLint c_uMode = glGetUniformLocation(comp_prog, "uMode");
  GLint c_uInt = glGetUniformLocation(comp_prog, "uIntensity");
  GLint c_uTime = glGetUniformLocation(comp_prog, "uTime");

  GLint fl_aPos = glGetAttribLocation(blit_prog, "aPosition");
  GLint fl_aTex = glGetAttribLocation(blit_prog, "aTexCoord");
  GLint fl_uTex = glGetUniformLocation(blit_prog, "sTex");

  auto run_blur = [&](GLuint src_t, GLuint dst_f, float sx, float sy, float thresh) {
    glBindFramebuffer(GL_FRAMEBUFFER, dst_f);
    glViewport(0, 0, blur_w, blur_h);
    glUseProgram(blur_prog);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, src_t);
    glUniform1i(b_uTex, 0);
    glUniform2f(b_uStep, sx, sy);
    glUniform1f(b_uThresh, thresh);
    glEnableVertexAttribArray(b_aPos);
    glVertexAttribPointer(b_aPos, 2, GL_FLOAT, GL_FALSE, 16, fbo_verts);
    glEnableVertexAttribArray(b_aTex);
    glVertexAttribPointer(b_aTex, 2, GL_FLOAT, GL_FALSE, 16, fbo_verts + 2);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glDisableVertexAttribArray(b_aPos);
    glDisableVertexAttribArray(b_aTex);
  };

  FILE* in_fp = nullptr;
  if (slide_paths.empty()) {
    if (in_path.empty() || in_path == "-") {
      in_fp = stdin;
    } else {
      in_fp = std::fopen(in_path.c_str(), "rb");
      if (!in_fp) {
        std::fprintf(stderr, "[SinhalaGpuPipe] Cannot open in-path: %s\n", in_path.c_str());
        return 56;
      }
    }
  }

  FILE* out_fp = nullptr;
  if (out_path.empty() || out_path == "-") {
    out_fp = stdout;
  } else {
    out_fp = std::fopen(out_path.c_str(), "wb");
    if (!out_fp) {
      std::fprintf(stderr, "[SinhalaGpuPipe] Cannot open out-path: %s\n", out_path.c_str());
      if (in_fp && in_fp != stdin) std::fclose(in_fp);
      return 57;
    }
  }

  const size_t frame_bytes = static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 4u;
  std::vector<uint8_t> in_buf(frame_bytes);
  std::vector<uint8_t> out_buf(frame_bytes);
  const float short_side = std::max(1.0f, static_cast<float>(std::min(out_w, out_h)));
  const float asp_x = static_cast<float>(out_w) / short_side;
  const float asp_y = static_cast<float>(out_h) / short_side;
  const float inv_bw = 1.0f / static_cast<float>(blur_w);
  const float inv_bh = 1.0f / static_cast<float>(blur_h);

  glDisable(GL_BLEND);
  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  glPixelStorei(GL_PACK_ALIGNMENT, 1);

  int loaded_slide_idx = -1;
  int frames_done = 0;

  for (int f = 0; (total_frames <= 0 || f < total_frames) && !g_sig_stop.load(); ++f) {
    if (!slide_paths.empty()) {
      const int slide_cnt = static_cast<int>(slide_paths.size());
      const int denom = std::max(1, total_frames);
      int slide_idx = (slide_cnt <= 1)
                          ? 0
                          : std::min(slide_cnt - 1, static_cast<int>((static_cast<int64_t>(f) * slide_cnt) / denom));
      if (slide_idx != loaded_slide_idx) {
        FILE* sf = std::fopen(slide_paths[slide_idx].c_str(), "rb");
        if (!sf || !ReadExactFile(sf, in_buf.data(), frame_bytes)) {
          if (sf) std::fclose(sf);
          std::fprintf(stderr, "[SinhalaGpuPipe] Failed reading raw slide %s\n", slide_paths[slide_idx].c_str());
          break;
        }
        std::fclose(sf);
        glBindTexture(GL_TEXTURE_2D, src_tex);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, out_w, out_h, GL_RGBA, GL_UNSIGNED_BYTE, in_buf.data());
        loaded_slide_idx = slide_idx;
      }
    } else {
      if (!ReadExactFile(in_fp, in_buf.data(), frame_bytes)) {
        break;
      }
      glBindTexture(GL_TEXTURE_2D, src_tex);
      glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, out_w, out_h, GL_RGBA, GL_UNSIGNED_BYTE, in_buf.data());
    }

    const GpuFxFrameParams& fp =
        (static_cast<size_t>(f) < fx_table.size()) ? fx_table[f] : fx_table.back();

    // Pass 1: Primary 25-shader + 16-param Pro Color Grade into scene_fbo (Android orientation)
    glBindFramebuffer(GL_FRAMEBUFFER, scene_fbo);
    glViewport(0, 0, out_w, out_h);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(prim_prog);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, src_tex);
    glUniform1i(p_uTex, 0);
    glUniform1f(p_uDim, fp.dim_alpha);
    glUniform1f(p_uFragAlpha, fp.bg_alpha);
    glUniform1f(p_uBrightness, fp.brightness);
    glUniform1f(p_uContrast, fp.contrast);
    glUniform1f(p_uSaturation, fp.saturation);
    glUniform1f(p_uWarmth, fp.warmth);
    glUniform1f(p_uFade, fp.fade);
    glUniform1f(p_uVignette, fp.vignette);
    glUniform2f(p_uAspect, asp_x, asp_y);
    glUniform1f(p_uShaderFx, fp.shader_fx);
    glUniform1f(p_uFxInt, fp.fx_intensity);
    glUniform1f(p_uFxTime, fp.time_sec);
    glUniform4f(p_uProTone, fp.highlights, fp.shadows, fp.clarity, fp.vibrance);
    glUniform4f(p_uProDetail, fp.sharpen, fp.grain, fp.hue_shift_rad, fp.tint);
    glUniform3f(p_uWheelLift, fp.wheel_lift_r, fp.wheel_lift_g, fp.wheel_lift_b);
    glUniform3f(p_uWheelGain, fp.wheel_gain_r, fp.wheel_gain_g, fp.wheel_gain_b);
    glUniform1f(p_uSkinSmooth, fp.skin_smooth);
    glUniform4f(p_uBgScaleShift, fp.bg_scale_x, fp.bg_scale_y, fp.bg_shift_x, fp.bg_shift_y);
    glUniform1f(p_uBgRotRad, fp.bg_rot_rad);
    glUniform2f(p_uBgAspect, asp_x, asp_y);
    glUniform2f(p_uBgAlphaSkew, fp.bg_alpha, fp.bg_skew_x);

    glEnableVertexAttribArray(p_aPos);
    glVertexAttribPointer(p_aPos, 2, GL_FLOAT, GL_FALSE, 16, quad_verts);
    glEnableVertexAttribArray(p_aTex);
    glVertexAttribPointer(p_aTex, 2, GL_FLOAT, GL_FALSE, 16, quad_verts + 2);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glDisableVertexAttribArray(p_aPos);
    glDisableVertexAttribArray(p_aTex);

    GLuint final_src_tex = scene_tex;

    // Pass 1B: Multi-pass 2-FBO PingPongPostFx (modes 1..8)
    const int pmode = static_cast<int>(fp.post_fx_mode + 0.5f);
    if (pmode > 0 && fp.post_fx_int > 0.01f) {
      if (pmode == 3) {
        run_blur(scene_tex, blur_fbo_a, inv_bw * 3.2f, 0.0f, 0.58f);
        run_blur(blur_tex_a, blur_fbo_b, inv_bw * 6.0f, inv_bh * 0.35f, 0.0f);
      } else if (pmode == 4 || pmode == 8) {
        const float spread = (pmode == 8) ? (1.8f + 1.8f * fp.post_fx_int) : 1.6f;
        run_blur(scene_tex, blur_fbo_a, inv_bw * spread, 0.0f, 0.0f);
        run_blur(blur_tex_a, blur_fbo_b, 0.0f, inv_bh * spread, 0.0f);
        run_blur(blur_tex_b, blur_fbo_a, inv_bw * (spread * 1.5f), 0.0f, 0.0f);
        run_blur(blur_tex_a, blur_fbo_b, 0.0f, inv_bh * (spread * 1.5f), 0.0f);
      } else if (pmode == 5 || pmode == 7) {
        run_blur(scene_tex, blur_fbo_a, inv_bw * 1.8f, 0.0f, 0.56f);
        run_blur(blur_tex_a, blur_fbo_b, 0.0f, inv_bh * 1.8f, 0.0f);
      } else {
        const float thresh = (pmode == 1) ? 0.48f : 0.54f;
        run_blur(scene_tex, blur_fbo_a, inv_bw * 1.5f, 0.0f, thresh);
        run_blur(blur_tex_a, blur_fbo_b, 0.0f, inv_bh * 1.5f, 0.0f);
        run_blur(blur_tex_b, blur_fbo_a, inv_bw * 2.8f, 0.0f, 0.0f);
        run_blur(blur_tex_a, blur_fbo_b, 0.0f, inv_bh * 2.8f, 0.0f);
      }

      glBindFramebuffer(GL_FRAMEBUFFER, post_fbo);
      glViewport(0, 0, out_w, out_h);
      glUseProgram(comp_prog);
      glActiveTexture(GL_TEXTURE0);
      glBindTexture(GL_TEXTURE_2D, scene_tex);
      glUniform1i(c_uScene, 0);
      glActiveTexture(GL_TEXTURE1);
      glBindTexture(GL_TEXTURE_2D, blur_tex_b);
      glUniform1i(c_uBlur, 1);
      glUniform1f(c_uMode, static_cast<float>(pmode));
      glUniform1f(c_uInt, fp.post_fx_int);
      glUniform1f(c_uTime, fp.time_sec);
      glEnableVertexAttribArray(c_aPos);
      glVertexAttribPointer(c_aPos, 2, GL_FLOAT, GL_FALSE, 16, fbo_verts);
      glEnableVertexAttribArray(c_aTex);
      glVertexAttribPointer(c_aTex, 2, GL_FLOAT, GL_FALSE, 16, fbo_verts + 2);
      glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
      glDisableVertexAttribArray(c_aPos);
      glDisableVertexAttribArray(c_aTex);
      glActiveTexture(GL_TEXTURE1);
      glBindTexture(GL_TEXTURE_2D, 0);
      glActiveTexture(GL_TEXTURE0);
      final_src_tex = post_tex;
    }

    // Pass 2: GPU Y-flip into out_fbo so glReadPixels outputs upright top-to-bottom RGBA!
    glBindFramebuffer(GL_FRAMEBUFFER, out_fbo);
    glViewport(0, 0, out_w, out_h);
    glUseProgram(blit_prog);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, final_src_tex);
    glUniform1i(fl_uTex, 0);
    glEnableVertexAttribArray(fl_aPos);
    glVertexAttribPointer(fl_aPos, 2, GL_FLOAT, GL_FALSE, 16, quad_verts);
    glEnableVertexAttribArray(fl_aTex);
    glVertexAttribPointer(fl_aTex, 2, GL_FLOAT, GL_FALSE, 16, quad_verts + 2);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glDisableVertexAttribArray(fl_aPos);
    glDisableVertexAttribArray(fl_aTex);

    glReadPixels(0, 0, out_w, out_h, GL_RGBA, GL_UNSIGNED_BYTE, out_buf.data());
    if (!WriteExactFile(out_fp, out_buf.data(), frame_bytes)) {
      break;
    }
    ++frames_done;
  }

  std::fflush(out_fp);
  if (in_fp && in_fp != stdin) std::fclose(in_fp);
  if (out_fp && out_fp != stdout) std::fclose(out_fp);

  glBindFramebuffer(GL_FRAMEBUFFER, 0);
  GLuint fbos[5] = {scene_fbo, post_fbo, out_fbo, blur_fbo_a, blur_fbo_b};
  GLuint texs[6] = {scene_tex, post_tex, out_tex, blur_tex_a, blur_tex_b, src_tex};
  glDeleteFramebuffers(5, fbos);
  glDeleteTextures(6, texs);
  glDeleteProgram(prim_prog);
  glDeleteProgram(blur_prog);
  glDeleteProgram(comp_prog);
  glDeleteProgram(blit_prog);
  eglMakeCurrent(st.display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
  std::fprintf(stderr, "[SinhalaGpuPipe] Processed %d frames (%dx%d) on %s\n",
               frames_done, out_w, out_h, st.gl_renderer.c_str());
  return frames_done > 0 ? 0 : 58;
}

// ============================================================================
// Direct GPU FBO Capture + On-GPU Premultiplied Composite + On-GPU BT.709 NV12
// (or On-GPU Straight-RGBA) -> Zero-Copy POSIX `/dev/shm` Ring Buffer!
// ============================================================================

enum class DirectCaptureMode {
  kNone = 0,
  kNv12 = 1,
  kStraightRgba = 2,
};

struct DirectCaptureState {
  DirectCaptureMode mode = DirectCaptureMode::kNone;
  int out_w = 0;
  int out_h = 0;
  int tag_rows = 4;
  int fbo_h = 0;
  int total_frames = 0;
  int blur_w = 64;
  int blur_h = 64;

  // POSIX Shared Memory mmap
  int shm_fd = -1;
  uint8_t* shm_ptr = nullptr;
  size_t shm_size = 0;
  size_t slot_bytes = 0;
  uint32_t num_slots = 0;

  // Optional static/slideshow BG slides & per-frame Mobile FX/ColorGrade table
  std::vector<std::string> slide_paths;
  std::vector<GpuFxFrameParams> fx_table;
  std::vector<uint8_t> slide_buf;
  int loaded_slide_idx = -1;

  // GL programs & FBOs (created and used exclusively on Platform Thread's shared `cap_ctx`!)
  GLuint prim_prog = 0;
  GLuint blur_prog = 0;
  GLuint comp_prog = 0;
  GLuint overlay_prog = 0;
  GLuint nv12_prog = 0;
  GLuint straight_flip_prog = 0;

  GLuint bg_tex = 0;
  GLuint scene_fbo = 0, scene_tex = 0;
  GLuint post_fbo = 0, post_tex = 0;
  GLuint blur_fbo_a = 0, blur_tex_a = 0;
  GLuint blur_fbo_b = 0, blur_tex_b = 0;
  GLuint nv12_fbo = 0, nv12_tex = 0;
  GLuint out_rgba_fbo = 0, out_rgba_tex = 0;

  // Cached locations
  GLint p_aPos = -1, p_aTex = -1, p_uTex = -1, p_uDim = -1, p_uFragAlpha = -1;
  GLint p_uBrightness = -1, p_uContrast = -1, p_uSaturation = -1, p_uWarmth = -1;
  GLint p_uFade = -1, p_uVignette = -1, p_uAspect = -1, p_uShaderFx = -1;
  GLint p_uFxInt = -1, p_uFxTime = -1, p_uProTone = -1, p_uProDetail = -1;
  GLint p_uWheelLift = -1, p_uWheelGain = -1, p_uSkinSmooth = -1;
  GLint p_uBgScaleShift = -1, p_uBgRotRad = -1, p_uBgAspect = -1, p_uBgAlphaSkew = -1;

  GLint b_aPos = -1, b_aTex = -1, b_uTex = -1, b_uStep = -1, b_uThresh = -1;
  GLint c_aPos = -1, c_aTex = -1, c_uScene = -1, c_uBlur = -1, c_uMode = -1, c_uInt = -1, c_uTime = -1;
  GLint o_aPos = -1, o_aTex = -1, o_uTex = -1;
  GLint nv_aPos = -1, nv_aTex = -1, nv_uTex = -1, nv_uSize = -1, nv_uVRange = -1;
  GLint sf_aPos = -1, sf_aTex = -1, sf_uTex = -1;

  bool gl_initialized = false;
  uint64_t frames_captured = 0;
};

static bool InitDirectCapture(
    EmbedderState& st,
    DirectCaptureState& dc,
    DirectCaptureMode mode,
    int out_w,
    int out_h,
    int total_frames,
    const std::string& shm_path,
    uint32_t num_slots,
    const std::string& fx_frames_path,
    const std::string& bg_slides_path) {
  if (st.cap_ctx == EGL_NO_CONTEXT || st.cap_surface == EGL_NO_SURFACE) {
    std::fprintf(stderr, "[SinhalaDirectCap] Shared cap_ctx unavailable.\n");
    return false;
  }
  if (mode == DirectCaptureMode::kNv12 && ((out_w % 4) != 0 || (out_h % 2) != 0)) {
    std::fprintf(stderr, "[SinhalaDirectCap] NV12 requires width%%4==0 and height%%2==0 (got %dx%d).\n", out_w, out_h);
    return false;
  }

  dc.mode = mode;
  dc.out_w = out_w;
  dc.out_h = out_h;
  dc.tag_rows = 4;
  dc.fbo_h = out_h + dc.tag_rows;
  dc.total_frames = total_frames;
  dc.blur_w = std::max(64, out_w / 2);
  dc.blur_h = std::max(64, out_h / 2);
  dc.num_slots = std::max<uint32_t>(1u, num_slots);
  dc.slot_bytes = (mode == DirectCaptureMode::kNv12)
                      ? (static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 3u / 2u)
                      : (static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 4u);
  dc.shm_size = dc.slot_bytes * static_cast<size_t>(dc.num_slots);

  dc.shm_fd = ::open(shm_path.c_str(), O_RDWR);
  if (dc.shm_fd < 0) {
    std::fprintf(stderr, "[SinhalaDirectCap] Cannot open shm file: %s\n", shm_path.c_str());
    return false;
  }
  void* mapped = ::mmap(nullptr, dc.shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, dc.shm_fd, 0);
  if (mapped == MAP_FAILED) {
    std::fprintf(stderr, "[SinhalaDirectCap] mmap failed (%zu bytes) on %s\n", dc.shm_size, shm_path.c_str());
    ::close(dc.shm_fd);
    dc.shm_fd = -1;
    return false;
  }
  dc.shm_ptr = static_cast<uint8_t*>(mapped);

  // Load optional per-frame FX/ColorGrade binary table
  if (!fx_frames_path.empty()) {
    std::ifstream fx_in(fx_frames_path, std::ios::binary | std::ios::ate);
    if (fx_in) {
      std::streamsize sz = fx_in.tellg();
      fx_in.seekg(0, std::ios::beg);
      size_t count = static_cast<size_t>(sz) / sizeof(GpuFxFrameParams);
      if (count > 0) {
        dc.fx_table.resize(count);
        fx_in.read(reinterpret_cast<char*>(dc.fx_table.data()),
                   static_cast<std::streamsize>(count * sizeof(GpuFxFrameParams)));
      }
    }
  }
  if (dc.fx_table.empty()) {
    GpuFxFrameParams def = {};
    def.contrast = 1.0f;
    def.saturation = 1.0f;
    def.wheel_gain_r = def.wheel_gain_g = def.wheel_gain_b = 1.0f;
    def.bg_scale_x = def.bg_scale_y = def.bg_alpha = 1.0f;
    dc.fx_table.push_back(def);
  }

  // Load optional raw RGBA background slide list
  if (!bg_slides_path.empty()) {
    std::ifstream sl_in(bg_slides_path);
    std::string line;
    while (std::getline(sl_in, line)) {
      while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
      if (!line.empty()) dc.slide_paths.push_back(line);
    }
    if (!dc.slide_paths.empty()) {
      dc.slide_buf.resize(static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 4u);
    }
  }

  // Bind Platform Thread's dedicated shared capture EGL context ONCE
  if (!eglMakeCurrent(st.display, st.cap_surface, st.cap_surface, st.cap_ctx)) {
    std::fprintf(stderr, "[SinhalaDirectCap] eglMakeCurrent(cap_ctx) failed.\n");
    return false;
  }

  if (mode == DirectCaptureMode::kNv12) {
    dc.nv12_prog = LinkGlProgram(kSimpleVs, kNv12PackedFs);
    if (!dc.nv12_prog) return false;
    dc.nv_aPos = glGetAttribLocation(dc.nv12_prog, "aPosition");
    dc.nv_aTex = glGetAttribLocation(dc.nv12_prog, "aTexCoord");
    dc.nv_uTex = glGetUniformLocation(dc.nv12_prog, "sTex");
    dc.nv_uSize = glGetUniformLocation(dc.nv12_prog, "uSize");
    dc.nv_uVRange = glGetUniformLocation(dc.nv12_prog, "uVRange");
    if (!CreateFboTarget(out_w / 4, (out_h * 3) / 2, dc.nv12_fbo, dc.nv12_tex)) {
      return false;
    }

    if (!dc.slide_paths.empty()) {
      dc.prim_prog = LinkGlProgram(kPrimaryVs, kPrimaryFs);
      dc.blur_prog = LinkGlProgram(kSimpleVs, kBlurFs);
      dc.comp_prog = LinkGlProgram(kSimpleVs, kCompFs);
      dc.overlay_prog = LinkGlProgram(kSimpleVs, kOverlayPremulFs);
      if (!dc.prim_prog || !dc.blur_prog || !dc.comp_prog || !dc.overlay_prog) return false;
      if (!CreateFboTarget(out_w, out_h, dc.scene_fbo, dc.scene_tex) ||
          !CreateFboTarget(out_w, out_h, dc.post_fbo, dc.post_tex) ||
          !CreateFboTarget(dc.blur_w, dc.blur_h, dc.blur_fbo_a, dc.blur_tex_a) ||
          !CreateFboTarget(dc.blur_w, dc.blur_h, dc.blur_fbo_b, dc.blur_tex_b)) {
        return false;
      }
      glGenTextures(1, &dc.bg_tex);
      glBindTexture(GL_TEXTURE_2D, dc.bg_tex);
      glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, out_w, out_h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
      glBindTexture(GL_TEXTURE_2D, 0);

      dc.p_aPos = glGetAttribLocation(dc.prim_prog, "aPosition");
      dc.p_aTex = glGetAttribLocation(dc.prim_prog, "aTexCoord");
      dc.p_uTex = glGetUniformLocation(dc.prim_prog, "sTexture");
      dc.p_uDim = glGetUniformLocation(dc.prim_prog, "uDimAlpha");
      dc.p_uFragAlpha = glGetUniformLocation(dc.prim_prog, "uFragAlpha");
      dc.p_uBrightness = glGetUniformLocation(dc.prim_prog, "uBrightness");
      dc.p_uContrast = glGetUniformLocation(dc.prim_prog, "uContrast");
      dc.p_uSaturation = glGetUniformLocation(dc.prim_prog, "uSaturation");
      dc.p_uWarmth = glGetUniformLocation(dc.prim_prog, "uWarmth");
      dc.p_uFade = glGetUniformLocation(dc.prim_prog, "uFade");
      dc.p_uVignette = glGetUniformLocation(dc.prim_prog, "uVignette");
      dc.p_uAspect = glGetUniformLocation(dc.prim_prog, "uAspect");
      dc.p_uShaderFx = glGetUniformLocation(dc.prim_prog, "uShaderFx");
      dc.p_uFxInt = glGetUniformLocation(dc.prim_prog, "uFxIntensity");
      dc.p_uFxTime = glGetUniformLocation(dc.prim_prog, "uFxTime");
      dc.p_uProTone = glGetUniformLocation(dc.prim_prog, "uProTone");
      dc.p_uProDetail = glGetUniformLocation(dc.prim_prog, "uProDetail");
      dc.p_uWheelLift = glGetUniformLocation(dc.prim_prog, "uWheelLift");
      dc.p_uWheelGain = glGetUniformLocation(dc.prim_prog, "uWheelGain");
      dc.p_uSkinSmooth = glGetUniformLocation(dc.prim_prog, "uSkinSmooth");
      dc.p_uBgScaleShift = glGetUniformLocation(dc.prim_prog, "uBgScaleShift");
      dc.p_uBgRotRad = glGetUniformLocation(dc.prim_prog, "uBgRotRad");
      dc.p_uBgAspect = glGetUniformLocation(dc.prim_prog, "uBgAspect");
      dc.p_uBgAlphaSkew = glGetUniformLocation(dc.prim_prog, "uBgAlphaSkew");

      dc.b_aPos = glGetAttribLocation(dc.blur_prog, "aPosition");
      dc.b_aTex = glGetAttribLocation(dc.blur_prog, "aTexCoord");
      dc.b_uTex = glGetUniformLocation(dc.blur_prog, "sTexture");
      dc.b_uStep = glGetUniformLocation(dc.blur_prog, "uTexelStep");
      dc.b_uThresh = glGetUniformLocation(dc.blur_prog, "uThreshold");

      dc.c_aPos = glGetAttribLocation(dc.comp_prog, "aPosition");
      dc.c_aTex = glGetAttribLocation(dc.comp_prog, "aTexCoord");
      dc.c_uScene = glGetUniformLocation(dc.comp_prog, "sSceneTex");
      dc.c_uBlur = glGetUniformLocation(dc.comp_prog, "sBlurTex");
      dc.c_uMode = glGetUniformLocation(dc.comp_prog, "uMode");
      dc.c_uInt = glGetUniformLocation(dc.comp_prog, "uIntensity");
      dc.c_uTime = glGetUniformLocation(dc.comp_prog, "uTime");

      dc.o_aPos = glGetAttribLocation(dc.overlay_prog, "aPosition");
      dc.o_aTex = glGetAttribLocation(dc.overlay_prog, "aTexCoord");
      dc.o_uTex = glGetUniformLocation(dc.overlay_prog, "sTex");
    }
  } else if (mode == DirectCaptureMode::kStraightRgba) {
    dc.straight_flip_prog = LinkGlProgram(kSimpleVs, kStraightRgbaFlipFs);
    if (!dc.straight_flip_prog) return false;
    dc.sf_aPos = glGetAttribLocation(dc.straight_flip_prog, "aPosition");
    dc.sf_aTex = glGetAttribLocation(dc.straight_flip_prog, "aTexCoord");
    dc.sf_uTex = glGetUniformLocation(dc.straight_flip_prog, "sTex");
    if (!CreateFboTarget(out_w, out_h, dc.out_rgba_fbo, dc.out_rgba_tex)) return false;
  }

  glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
  glPixelStorei(GL_PACK_ALIGNMENT, 1);
  dc.gl_initialized = true;
  st.direct_cap = &dc;
  return true;
}

static bool CaptureDirectFrameToShm(
    EmbedderState& st,
    uint32_t frame_idx,
    uint32_t slot_idx,
    uint32_t flags) {
  DirectCaptureState* dc = st.direct_cap;
  if (!dc || !dc->gl_initialized || !dc->shm_ptr) return false;
  if (slot_idx >= dc->num_slots) return false;

  const bool skip_overlay = (flags & 1u) != 0;
  const bool flutter_opaque = (flags & 2u) != 0;
  if (!skip_overlay && st.color_tex == 0) return false;

  static const float kQuadVerts[16] = {
      -1.0f, -1.0f, 0.0f, 1.0f,
       1.0f, -1.0f, 1.0f, 1.0f,
      -1.0f,  1.0f, 0.0f, 0.0f,
       1.0f,  1.0f, 1.0f, 0.0f,
  };
  static const float kFboVerts[16] = {
      -1.0f, -1.0f, 0.0f, 0.0f,
       1.0f, -1.0f, 1.0f, 0.0f,
      -1.0f,  1.0f, 0.0f, 1.0f,
       1.0f,  1.0f, 1.0f, 1.0f,
  };

  const float tag_v_min = static_cast<float>(dc->tag_rows) / static_cast<float>(std::max(1, dc->fbo_h));
  const float tag_v_span = static_cast<float>(dc->out_h) / static_cast<float>(std::max(1, dc->fbo_h));
  const float overlay_verts[16] = {
      -1.0f, -1.0f, 0.0f, tag_v_min,
       1.0f, -1.0f, 1.0f, tag_v_min,
      -1.0f,  1.0f, 0.0f, 1.0f,
       1.0f,  1.0f, 1.0f, 1.0f,
  };
  const float straight_verts[16] = {
      -1.0f, -1.0f, 0.0f, 1.0f,
       1.0f, -1.0f, 1.0f, 1.0f,
      -1.0f,  1.0f, 0.0f, tag_v_min,
       1.0f,  1.0f, 1.0f, tag_v_min,
  };

  uint8_t* dst_ptr = dc->shm_ptr + static_cast<size_t>(slot_idx) * dc->slot_bytes;

  if (dc->mode == DirectCaptureMode::kStraightRgba) {
    glDisable(GL_BLEND);
    glBindFramebuffer(GL_FRAMEBUFFER, dc->out_rgba_fbo);
    glViewport(0, 0, dc->out_w, dc->out_h);
    glUseProgram(dc->straight_flip_prog);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, st.color_tex);
    glUniform1i(dc->sf_uTex, 0);
    glEnableVertexAttribArray(dc->sf_aPos);
    glVertexAttribPointer(dc->sf_aPos, 2, GL_FLOAT, GL_FALSE, 16, straight_verts);
    glEnableVertexAttribArray(dc->sf_aTex);
    glVertexAttribPointer(dc->sf_aTex, 2, GL_FLOAT, GL_FALSE, 16, straight_verts + 2);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glDisableVertexAttribArray(dc->sf_aPos);
    glDisableVertexAttribArray(dc->sf_aTex);
    glReadPixels(0, 0, dc->out_w, dc->out_h, GL_RGBA, GL_UNSIGNED_BYTE, dst_ptr);
    dc->frames_captured++;
    return true;
  }

  // DIRECT_NV12 mode
  GLuint final_tex = st.color_tex;
  bool final_is_flutter_fbo = true;
  if (!flutter_opaque && !dc->slide_paths.empty()) {
    const int slide_cnt = static_cast<int>(dc->slide_paths.size());
    const int denom = std::max(1, dc->total_frames);
    int slide_idx = (slide_cnt <= 1)
                        ? 0
                        : std::min(slide_cnt - 1,
                                   static_cast<int>((static_cast<int64_t>(frame_idx) * slide_cnt) / denom));
    if (slide_idx != dc->loaded_slide_idx) {
      FILE* sf = std::fopen(dc->slide_paths[slide_idx].c_str(), "rb");
      if (!sf || !ReadExactFile(sf, dc->slide_buf.data(), dc->slide_buf.size())) {
        if (sf) std::fclose(sf);
        return false;
      }
      std::fclose(sf);
      glBindTexture(GL_TEXTURE_2D, dc->bg_tex);
      glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, dc->out_w, dc->out_h,
                      GL_RGBA, GL_UNSIGNED_BYTE, dc->slide_buf.data());
      dc->loaded_slide_idx = slide_idx;
    }

    const GpuFxFrameParams& fp =
        (static_cast<size_t>(frame_idx) < dc->fx_table.size()) ? dc->fx_table[frame_idx] : dc->fx_table.back();
    const float short_side = std::max(1.0f, static_cast<float>(std::min(dc->out_w, dc->out_h)));
    const float asp_x = static_cast<float>(dc->out_w) / short_side;
    const float asp_y = static_cast<float>(dc->out_h) / short_side;

    // Pass 1: Background Photo + 25 Mobile GLSL Shaders + 16-param Pro Grade + BgTransform
    glDisable(GL_BLEND);
    glBindFramebuffer(GL_FRAMEBUFFER, dc->scene_fbo);
    glViewport(0, 0, dc->out_w, dc->out_h);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(dc->prim_prog);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, dc->bg_tex);
    glUniform1i(dc->p_uTex, 0);
    glUniform1f(dc->p_uDim, fp.dim_alpha);
    glUniform1f(dc->p_uFragAlpha, fp.bg_alpha);
    glUniform1f(dc->p_uBrightness, fp.brightness);
    glUniform1f(dc->p_uContrast, fp.contrast);
    glUniform1f(dc->p_uSaturation, fp.saturation);
    glUniform1f(dc->p_uWarmth, fp.warmth);
    glUniform1f(dc->p_uFade, fp.fade);
    glUniform1f(dc->p_uVignette, fp.vignette);
    glUniform2f(dc->p_uAspect, asp_x, asp_y);
    glUniform1f(dc->p_uShaderFx, fp.shader_fx);
    glUniform1f(dc->p_uFxInt, fp.fx_intensity);
    glUniform1f(dc->p_uFxTime, fp.time_sec);
    glUniform4f(dc->p_uProTone, fp.highlights, fp.shadows, fp.clarity, fp.vibrance);
    glUniform4f(dc->p_uProDetail, fp.sharpen, fp.grain, fp.hue_shift_rad, fp.tint);
    glUniform3f(dc->p_uWheelLift, fp.wheel_lift_r, fp.wheel_lift_g, fp.wheel_lift_b);
    glUniform3f(dc->p_uWheelGain, fp.wheel_gain_r, fp.wheel_gain_g, fp.wheel_gain_b);
    glUniform1f(dc->p_uSkinSmooth, fp.skin_smooth);
    glUniform4f(dc->p_uBgScaleShift, fp.bg_scale_x, fp.bg_scale_y, fp.bg_shift_x, fp.bg_shift_y);
    glUniform1f(dc->p_uBgRotRad, fp.bg_rot_rad);
    glUniform2f(dc->p_uBgAspect, asp_x, asp_y);
    glUniform2f(dc->p_uBgAlphaSkew, fp.bg_alpha, fp.bg_skew_x);
    glEnableVertexAttribArray(dc->p_aPos);
    glVertexAttribPointer(dc->p_aPos, 2, GL_FLOAT, GL_FALSE, 16, kQuadVerts);
    glEnableVertexAttribArray(dc->p_aTex);
    glVertexAttribPointer(dc->p_aTex, 2, GL_FLOAT, GL_FALSE, 16, kQuadVerts + 2);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glDisableVertexAttribArray(dc->p_aPos);
    glDisableVertexAttribArray(dc->p_aTex);

    GLuint target_fbo = dc->scene_fbo;
    final_tex = dc->scene_tex;
    final_is_flutter_fbo = false;

    // Pass 1B: Multi-pass 2-FBO PingPongPostFx (modes 1..8, 0 GPU passes when inactive!)
    const int pmode = static_cast<int>(fp.post_fx_mode + 0.5f);
    if (pmode > 0 && fp.post_fx_int > 0.01f) {
      const float inv_bw = 1.0f / static_cast<float>(dc->blur_w);
      const float inv_bh = 1.0f / static_cast<float>(dc->blur_h);
      auto run_blur = [&](GLuint src_t, GLuint dst_f, float sx, float sy, float thresh) {
        glBindFramebuffer(GL_FRAMEBUFFER, dst_f);
        glViewport(0, 0, dc->blur_w, dc->blur_h);
        glUseProgram(dc->blur_prog);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, src_t);
        glUniform1i(dc->b_uTex, 0);
        glUniform2f(dc->b_uStep, sx, sy);
        glUniform1f(dc->b_uThresh, thresh);
        glEnableVertexAttribArray(dc->b_aPos);
        glVertexAttribPointer(dc->b_aPos, 2, GL_FLOAT, GL_FALSE, 16, kFboVerts);
        glEnableVertexAttribArray(dc->b_aTex);
        glVertexAttribPointer(dc->b_aTex, 2, GL_FLOAT, GL_FALSE, 16, kFboVerts + 2);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        glDisableVertexAttribArray(dc->b_aPos);
        glDisableVertexAttribArray(dc->b_aTex);
      };
      if (pmode == 3) {
        run_blur(dc->scene_tex, dc->blur_fbo_a, inv_bw * 3.2f, 0.0f, 0.58f);
        run_blur(dc->blur_tex_a, dc->blur_fbo_b, inv_bw * 6.0f, inv_bh * 0.35f, 0.0f);
      } else if (pmode == 4 || pmode == 8) {
        const float spread = (pmode == 8) ? (1.8f + 1.8f * fp.post_fx_int) : 1.6f;
        run_blur(dc->scene_tex, dc->blur_fbo_a, inv_bw * spread, 0.0f, 0.0f);
        run_blur(dc->blur_tex_a, dc->blur_fbo_b, 0.0f, inv_bh * spread, 0.0f);
        run_blur(dc->blur_tex_b, dc->blur_fbo_a, inv_bw * (spread * 1.5f), 0.0f, 0.0f);
        run_blur(dc->blur_tex_a, dc->blur_fbo_b, 0.0f, inv_bh * (spread * 1.5f), 0.0f);
      } else if (pmode == 5 || pmode == 7) {
        run_blur(dc->scene_tex, dc->blur_fbo_a, inv_bw * 1.8f, 0.0f, 0.56f);
        run_blur(dc->blur_tex_a, dc->blur_fbo_b, 0.0f, inv_bh * 1.8f, 0.0f);
      } else {
        const float thresh = (pmode == 1) ? 0.48f : 0.54f;
        run_blur(dc->scene_tex, dc->blur_fbo_a, inv_bw * 1.5f, 0.0f, thresh);
        run_blur(dc->blur_tex_a, dc->blur_fbo_b, 0.0f, inv_bh * 1.5f, 0.0f);
        run_blur(dc->blur_tex_b, dc->blur_fbo_a, inv_bw * 2.8f, 0.0f, 0.0f);
        run_blur(dc->blur_tex_a, dc->blur_fbo_b, 0.0f, inv_bh * 2.8f, 0.0f);
      }
      glBindFramebuffer(GL_FRAMEBUFFER, dc->post_fbo);
      glViewport(0, 0, dc->out_w, dc->out_h);
      glUseProgram(dc->comp_prog);
      glActiveTexture(GL_TEXTURE0);
      glBindTexture(GL_TEXTURE_2D, dc->scene_tex);
      glUniform1i(dc->c_uScene, 0);
      glActiveTexture(GL_TEXTURE1);
      glBindTexture(GL_TEXTURE_2D, dc->blur_tex_b);
      glUniform1i(dc->c_uBlur, 1);
      glUniform1f(dc->c_uMode, static_cast<float>(pmode));
      glUniform1f(dc->c_uInt, fp.post_fx_int);
      glUniform1f(dc->c_uTime, fp.time_sec);
      glEnableVertexAttribArray(dc->c_aPos);
      glVertexAttribPointer(dc->c_aPos, 2, GL_FLOAT, GL_FALSE, 16, kFboVerts);
      glEnableVertexAttribArray(dc->c_aTex);
      glVertexAttribPointer(dc->c_aTex, 2, GL_FLOAT, GL_FALSE, 16, kFboVerts + 2);
      glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
      glDisableVertexAttribArray(dc->c_aPos);
      glDisableVertexAttribArray(dc->c_aTex);
      glActiveTexture(GL_TEXTURE1);
      glBindTexture(GL_TEXTURE_2D, 0);
      glActiveTexture(GL_TEXTURE0);
      target_fbo = dc->post_fbo;
      final_tex = dc->post_tex;
    }

    // Pass 2: Composite Flutter Skia premultiplied RGBA FBO (`st.color_tex`, cropping out bottom 4 tag rows!)
    // ON TOP using EXACT Android `glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA)`!
    if (!skip_overlay) {
      glBindFramebuffer(GL_FRAMEBUFFER, target_fbo);
      glViewport(0, 0, dc->out_w, dc->out_h);
      glEnable(GL_BLEND);
      glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
      glUseProgram(dc->overlay_prog);
      glActiveTexture(GL_TEXTURE0);
      glBindTexture(GL_TEXTURE_2D, st.color_tex);
      glUniform1i(dc->o_uTex, 0);
      glEnableVertexAttribArray(dc->o_aPos);
      glVertexAttribPointer(dc->o_aPos, 2, GL_FLOAT, GL_FALSE, 16, overlay_verts);
      glEnableVertexAttribArray(dc->o_aTex);
      glVertexAttribPointer(dc->o_aTex, 2, GL_FLOAT, GL_FALSE, 16, overlay_verts + 2);
      glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
      glDisableVertexAttribArray(dc->o_aPos);
      glDisableVertexAttribArray(dc->o_aTex);
      glDisable(GL_BLEND);
    }
  }

  // Pass 3: Single-pass combined ITU-R BT.709 RGBA -> NV12 (1 draw call + 1 single PCIe DMA readback!)
  const int nv_w = dc->out_w / 4;
  const int nv_h = (dc->out_h * 3) / 2;
  const float nv_v_min = final_is_flutter_fbo ? tag_v_min : 0.0f;
  const float nv_v_span = final_is_flutter_fbo ? tag_v_span : 1.0f;

  glDisable(GL_BLEND);
  glBindFramebuffer(GL_FRAMEBUFFER, dc->nv12_fbo);
  glViewport(0, 0, nv_w, nv_h);
  glUseProgram(dc->nv12_prog);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, final_tex);
  glUniform1i(dc->nv_uTex, 0);
  glUniform2f(dc->nv_uSize, static_cast<float>(dc->out_w), static_cast<float>(dc->out_h));
  glUniform2f(dc->nv_uVRange, nv_v_min, nv_v_span);
  glEnableVertexAttribArray(dc->nv_aPos);
  glVertexAttribPointer(dc->nv_aPos, 2, GL_FLOAT, GL_FALSE, 16, kFboVerts);
  if (dc->nv_aTex >= 0) {
    glEnableVertexAttribArray(dc->nv_aTex);
    glVertexAttribPointer(dc->nv_aTex, 2, GL_FLOAT, GL_FALSE, 16, kFboVerts + 2);
  }
  glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
  glDisableVertexAttribArray(dc->nv_aPos);
  if (dc->nv_aTex >= 0) glDisableVertexAttribArray(dc->nv_aTex);
  glReadPixels(0, 0, nv_w, nv_h, GL_RGBA, GL_UNSIGNED_BYTE, dst_ptr);

  dc->frames_captured++;
  return true;
}

static void DestroyDirectCapture(EmbedderState& st, DirectCaptureState& dc) {
  st.direct_cap = nullptr;
  if (dc.gl_initialized && st.display != EGL_NO_DISPLAY && st.cap_ctx != EGL_NO_CONTEXT) {
    if (eglMakeCurrent(st.display, st.cap_surface, st.cap_surface, st.cap_ctx)) {
      glBindFramebuffer(GL_FRAMEBUFFER, 0);
      GLuint fbos[] = {dc.scene_fbo, dc.post_fbo, dc.blur_fbo_a, dc.blur_fbo_b,
                       dc.nv12_fbo, dc.out_rgba_fbo};
      for (GLuint f : fbos) {
        if (f) glDeleteFramebuffers(1, &f);
      }
      GLuint texs[] = {dc.bg_tex, dc.scene_tex, dc.post_tex, dc.blur_tex_a, dc.blur_tex_b,
                       dc.nv12_tex, dc.out_rgba_tex};
      for (GLuint t : texs) {
        if (t) glDeleteTextures(1, &t);
      }
      GLuint progs[] = {dc.prim_prog, dc.blur_prog, dc.comp_prog, dc.overlay_prog,
                        dc.nv12_prog, dc.straight_flip_prog};
      for (GLuint p : progs) {
        if (p) glDeleteProgram(p);
      }
      eglMakeCurrent(st.display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    }
    dc.gl_initialized = false;
  }
  if (dc.shm_ptr && dc.shm_ptr != MAP_FAILED) {
    ::munmap(dc.shm_ptr, dc.shm_size);
    dc.shm_ptr = nullptr;
  }
  if (dc.shm_fd >= 0) {
    ::close(dc.shm_fd);
    dc.shm_fd = -1;
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGINT, OnSignal);
  std::signal(SIGTERM, OnSignal);
  std::signal(SIGPIPE, SIG_IGN);

  std::string assets_dir;
  std::string icu_path;
  std::string aot_elf_path;
  bool probe_gpu = false;
  bool allow_sw = false;
  bool gpu_shader_pipe = false;
  std::string direct_mode_str;
  std::string shm_path;
  uint32_t shm_slots = 4;
  double pixel_ratio = 1.0;
  int total_frames = 0;
  std::string fx_frames_path;
  std::string in_path;
  std::string bg_slides_path;
  std::string out_path;
  size_t win_w = 32;
  size_t win_h = 32;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--probe-gpu") {
      probe_gpu = true;
    } else if (a == "--allow-sw-gpu") {
      allow_sw = true;
    } else if (a == "--gpu-shader-pipe") {
      gpu_shader_pipe = true;
    } else if (a.rfind("--direct-mode=", 0) == 0) {
      direct_mode_str = a.substr(14);
    } else if (a.rfind("--shm-path=", 0) == 0) {
      shm_path = a.substr(11);
    } else if (a.rfind("--shm-slots=", 0) == 0) {
      shm_slots = static_cast<uint32_t>(std::max(1, std::stoi(a.substr(12))));
    } else if (a.rfind("--pixel-ratio=", 0) == 0) {
      pixel_ratio = std::max(0.25, std::stod(a.substr(14)));
    } else if (a.rfind("--assets-dir=", 0) == 0) {
      assets_dir = a.substr(13);
    } else if (a.rfind("--aot-elf=", 0) == 0) {
      aot_elf_path = a.substr(10);
    } else if (a.rfind("--icu-data=", 0) == 0) {
      icu_path = a.substr(11);
    } else if (a.rfind("--width=", 0) == 0) {
      win_w = std::max<size_t>(16, std::stoul(a.substr(8)));
    } else if (a.rfind("--height=", 0) == 0) {
      win_h = std::max<size_t>(16, std::stoul(a.substr(9)));
    } else if (a.rfind("--total-frames=", 0) == 0) {
      total_frames = std::max(0, std::stoi(a.substr(15)));
    } else if (a.rfind("--fx-frames=", 0) == 0) {
      fx_frames_path = a.substr(12);
    } else if (a.rfind("--in-path=", 0) == 0) {
      in_path = a.substr(10);
    } else if (a.rfind("--bg-slides=", 0) == 0) {
      bg_slides_path = a.substr(12);
    } else if (a.rfind("--out-path=", 0) == 0) {
      out_path = a.substr(11);
    }
  }

  EmbedderState st;
  st.platform_thread_id = std::this_thread::get_id();

  if (!InitHeadlessEgl(st, allow_sw || probe_gpu)) {
    std::fprintf(stderr, "[SinhalaGpuEmbedder] ERROR: Could not initialize headless EGL/OpenGL ES context.\n");
    return 41;
  }

  const bool is_aot_engine = FlutterEngineRunsAOTCompiledDartCode();
  std::fprintf(stderr, "[SinhalaGpuEmbedder] GL_VENDOR=%s\n", st.gl_vendor.c_str());
  std::fprintf(stderr, "[SinhalaGpuEmbedder] GL_RENDERER=%s\n", st.gl_renderer.c_str());
  std::fprintf(stderr, "[SinhalaGpuEmbedder] GL_VERSION=%s\n", st.gl_version.c_str());
  std::fprintf(stderr, "[SinhalaGpuEmbedder] HW_GPU=%d\n", st.is_hw_gpu ? 1 : 0);
  std::fprintf(stderr, "[SinhalaGpuEmbedder] AOT_MODE=%d\n", is_aot_engine ? 1 : 0);
  std::fflush(stderr);

  if (probe_gpu) {
    DestroyEgl(st);
    return st.is_hw_gpu ? 0 : 42;
  }

  if (!st.is_hw_gpu && !allow_sw) {
    std::fprintf(stderr, "[SinhalaGpuEmbedder] Refusing software EGL renderer (%s); pass --allow-sw-gpu to override.\n",
                 st.gl_renderer.c_str());
    DestroyEgl(st);
    return 42;
  }

  if (gpu_shader_pipe) {
    int rc = RunGpuShaderPipe(
        st,
        static_cast<int>(win_w),
        static_cast<int>(win_h),
        total_frames,
        fx_frames_path,
        in_path,
        bg_slides_path,
        out_path);
    DestroyEgl(st);
    return rc;
  }

  if (assets_dir.empty() || icu_path.empty()) {
    std::fprintf(stderr, "Usage: %s --assets-dir=<dir> --icu-data=<path> [--probe-gpu] [--allow-sw-gpu]\n", argv[0]);
    DestroyEgl(st);
    return 2;
  }

  DirectCaptureState direct_cap_state;
  if (!direct_mode_str.empty() && !shm_path.empty()) {
    DirectCaptureMode dm = DirectCaptureMode::kNone;
    if (direct_mode_str == "nv12") dm = DirectCaptureMode::kNv12;
    else if (direct_mode_str == "straight_rgba") dm = DirectCaptureMode::kStraightRgba;
    if (dm != DirectCaptureMode::kNone) {
      if (!InitDirectCapture(
              st, direct_cap_state, dm,
              static_cast<int>(win_w), static_cast<int>(win_h),
              total_frames, shm_path, shm_slots,
              fx_frames_path, bg_slides_path)) {
        std::fprintf(stderr, "[SinhalaGpuEmbedder] DirectCapture init failed.\n");
        DestroyDirectCapture(st, direct_cap_state);
        DestroyEgl(st);
        return 59;
      }
    }
  }

  // Configure Flutter OpenGL Renderer backed by NVIDIA T4 EGL
  FlutterRendererConfig renderer_cfg = {};
  renderer_cfg.type = kOpenGL;
  renderer_cfg.open_gl.struct_size = sizeof(FlutterOpenGLRendererConfig);
  renderer_cfg.open_gl.make_current = OnMakeCurrent;
  renderer_cfg.open_gl.clear_current = OnClearCurrent;
  renderer_cfg.open_gl.make_resource_current =
      (st.res_ctx != EGL_NO_CONTEXT) ? OnMakeResourceCurrent : nullptr;
  renderer_cfg.open_gl.fbo_with_frame_info_callback = OnFboWithFrameInfo;
  renderer_cfg.open_gl.present_with_info = OnPresentWithInfo;
  renderer_cfg.open_gl.fbo_reset_after_present = false;
  renderer_cfg.open_gl.gl_proc_resolver = OnGlProcResolver;

  // Platform thread task runner (UI, Raster, IO run on Flutter's own dedicated threads!)
  FlutterTaskRunnerDescription platform_tr = {};
  platform_tr.struct_size = sizeof(FlutterTaskRunnerDescription);
  platform_tr.user_data = &st;
  platform_tr.runs_task_on_current_thread_callback = OnRunsOnCurrentThread;
  platform_tr.post_task_callback = OnPostPlatformTask;
  platform_tr.identifier = 1;

  FlutterCustomTaskRunners custom_runners = {};
  custom_runners.struct_size = sizeof(FlutterCustomTaskRunners);
  custom_runners.platform_task_runner = &platform_tr;

  // Engine switches: use minimal flags in Release AOT mode (zero debug/VM-service overhead),
  // and disable Dart debug asserts & VM service when running on Debug JIT engine fallback.
  const char* aot_engine_argv[] = {
      argv[0],
      "--enable-impeller=false",
  };
  const char* jit_engine_argv[] = {
      argv[0],
      "--disable-dart-asserts",
      "--disable-vm-service",
      "--disable-service-auth-codes",
      "--enable-impeller=false",
  };

  FlutterEngineAOTData aot_data = nullptr;
  FlutterProjectArgs proj_args = {};
  proj_args.struct_size = sizeof(FlutterProjectArgs);
  proj_args.assets_path = assets_dir.c_str();
  proj_args.icu_data_path = icu_path.c_str();
  if (is_aot_engine) {
    if (aot_elf_path.empty()) {
      std::fprintf(stderr, "[SinhalaGpuEmbedder] ERROR: Release AOT engine requires --aot-elf=<libapp.so>\n");
      DestroyDirectCapture(st, direct_cap_state);
      DestroyEgl(st);
      return 12;
    }
    FlutterEngineAOTDataSource aot_src = {};
    aot_src.type = kFlutterEngineAOTDataSourceTypeElfPath;
    aot_src.elf_path = aot_elf_path.c_str();
    FlutterEngineResult aot_res = FlutterEngineCreateAOTData(&aot_src, &aot_data);
    if (aot_res != kSuccess || !aot_data) {
      std::fprintf(stderr, "[SinhalaGpuEmbedder] FlutterEngineCreateAOTData failed: %d (%s)\n",
                   static_cast<int>(aot_res), aot_elf_path.c_str());
      DestroyDirectCapture(st, direct_cap_state);
      DestroyEgl(st);
      return 13;
    }
    proj_args.aot_data = aot_data;
    proj_args.command_line_argc = static_cast<int>(sizeof(aot_engine_argv) / sizeof(aot_engine_argv[0]));
    proj_args.command_line_argv = aot_engine_argv;
  } else {
    proj_args.command_line_argc = static_cast<int>(sizeof(jit_engine_argv) / sizeof(jit_engine_argv[0]));
    proj_args.command_line_argv = jit_engine_argv;
  }
  proj_args.platform_message_callback = OnPlatformMessage;
  proj_args.vsync_callback = OnVsyncCallback;
  proj_args.custom_task_runners = &custom_runners;
  proj_args.shutdown_dart_vm_when_done = true;
  proj_args.log_message_callback = OnLogMessage;
  proj_args.log_tag = "SinhalaGpu";

  FlutterEngine engine = nullptr;
  FlutterEngineResult res = FlutterEngineInitialize(
      FLUTTER_ENGINE_VERSION, &renderer_cfg, &proj_args, &st, &engine);
  if (res != kSuccess || !engine) {
    std::fprintf(stderr, "[SinhalaGpuEmbedder] FlutterEngineInitialize failed: %d\n", static_cast<int>(res));
    if (aot_data) FlutterEngineCollectAOTData(aot_data);
    DestroyDirectCapture(st, direct_cap_state);
    DestroyEgl(st);
    return 10;
  }
  st.engine = engine;

  res = FlutterEngineRunInitialized(engine);
  if (res != kSuccess) {
    std::fprintf(stderr, "[SinhalaGpuEmbedder] FlutterEngineRunInitialized failed: %d\n", static_cast<int>(res));
    FlutterEngineShutdown(engine);
    if (aot_data) FlutterEngineCollectAOTData(aot_data);
    DestroyDirectCapture(st, direct_cap_state);
    DestroyEgl(st);
    return 11;
  }

  // Notify display & initial window metrics (in Direct Capture mode, root FBO IS the
  // full `outW x (outH + 4)` render target: top `outH` rows = exact video stage,
  // bottom 4 invisible rows = exact 24-bit Frame-ID token strip for zero-race Raster sync!)
  const size_t flutter_win_h =
      (st.direct_cap != nullptr) ? static_cast<size_t>(direct_cap_state.fbo_h) : win_h;
  FlutterEngineDisplay disp = {};
  disp.struct_size = sizeof(FlutterEngineDisplay);
  disp.display_id = 0;
  disp.single_display = true;
  disp.refresh_rate = 120.0;
  disp.width = win_w;
  disp.height = flutter_win_h;
  disp.device_pixel_ratio = pixel_ratio;
  FlutterEngineNotifyDisplayUpdate(
      engine, kFlutterEngineDisplaysUpdateTypeStartup, &disp, 1);

  FlutterWindowMetricsEvent metrics = {};
  metrics.struct_size = sizeof(FlutterWindowMetricsEvent);
  metrics.width = win_w;
  metrics.height = flutter_win_h;
  metrics.pixel_ratio = pixel_ratio;
  metrics.display_id = 0;
  metrics.view_id = 0;
  FlutterEngineSendWindowMetricsEvent(engine, &metrics);

  // Main Platform Event Loop: pumps instant vsync batons & scheduled platform tasks
  while (!st.should_exit.load() && !g_sig_stop.load()) {
    std::vector<intptr_t> vsyncs_now;
    std::vector<FlutterTask> tasks_now;
    uint64_t next_wait_ns = 0;
    bool has_future_task = false;

    {
      std::unique_lock<std::mutex> lock(st.loop_mu);
      const uint64_t now_ns = FlutterEngineGetCurrentTime();

      while (!st.pending_vsyncs.empty()) {
        vsyncs_now.push_back(st.pending_vsyncs.front());
        st.pending_vsyncs.pop();
      }
      while (!st.tasks.empty() && st.tasks.top().target_time_nanos <= now_ns) {
        tasks_now.push_back(st.tasks.top().task);
        st.tasks.pop();
      }
      if (vsyncs_now.empty() && tasks_now.empty() &&
          !st.should_exit.load() && !g_sig_stop.load()) {
        if (!st.tasks.empty()) {
          has_future_task = true;
          next_wait_ns = st.tasks.top().target_time_nanos > now_ns
                             ? (st.tasks.top().target_time_nanos - now_ns)
                             : 0;
        }
        auto wait_dur = has_future_task
                            ? std::chrono::nanoseconds(std::min<uint64_t>(next_wait_ns, 50'000'000ULL))
                            : std::chrono::milliseconds(50);
        st.loop_cv.wait_for(lock, wait_dur);
        continue;
      }
    }

    for (intptr_t baton : vsyncs_now) {
      const uint64_t now_ns = FlutterEngineGetCurrentTime();
      FlutterEngineOnVsync(engine, baton, now_ns, now_ns + 16'666'667ULL);
    }
    for (const FlutterTask& t : tasks_now) {
      FlutterEngineRunTask(engine, &t);
    }
  }

  // Drain any remaining vsync batons before shutdown (embedder API requirement!)
  {
    std::lock_guard<std::mutex> lock(st.loop_mu);
    while (!st.pending_vsyncs.empty()) {
      intptr_t baton = st.pending_vsyncs.front();
      st.pending_vsyncs.pop();
      const uint64_t now_ns = FlutterEngineGetCurrentTime();
      FlutterEngineOnVsync(engine, baton, now_ns, now_ns + 16'666'667ULL);
    }
  }

  FlutterEngineDeinitialize(engine);
  FlutterEngineShutdown(engine);
  if (aot_data) FlutterEngineCollectAOTData(aot_data);
  DestroyDirectCapture(st, direct_cap_state);
  DestroyEgl(st);
  return 0;
}
