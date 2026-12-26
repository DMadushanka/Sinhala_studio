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
#include <flutter_embedder.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

struct EmbedderState {
  // EGL / GLES state
  EGLDisplay display = EGL_NO_DISPLAY;
  EGLConfig config = nullptr;
  EGLContext main_ctx = EGL_NO_CONTEXT;
  EGLSurface main_surface = EGL_NO_SURFACE;
  EGLContext res_ctx = EGL_NO_CONTEXT;
  EGLSurface res_surface = EGL_NO_SURFACE;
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

  if (!eglMakeCurrent(dpy, main_surf, main_surf, main_ctx)) {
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
  if (st.res_ctx != EGL_NO_CONTEXT) eglDestroyContext(st.display, st.res_ctx);
  if (st.main_ctx != EGL_NO_CONTEXT) eglDestroyContext(st.display, st.main_ctx);
  if (st.res_surface != EGL_NO_SURFACE) eglDestroySurface(st.display, st.res_surface);
  if (st.main_surface != EGL_NO_SURFACE) eglDestroySurface(st.display, st.main_surface);
  eglTerminate(st.display);
  st.display = EGL_NO_DISPLAY;
  st.main_ctx = st.res_ctx = EGL_NO_CONTEXT;
  st.main_surface = st.res_surface = EGL_NO_SURFACE;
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

bool OnPresentWithInfo(void* /*user_data*/, const FlutterPresentInfo* /*info*/) {
  glFlush();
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

void OnPlatformMessage(const FlutterPlatformMessage* msg, void* user_data) {
  auto* st = static_cast<EmbedderState*>(user_data);
  if (!msg) return;
  if (msg->channel && std::strcmp(msg->channel, "sinhala_studio/shutdown") == 0) {
    st->should_exit.store(true);
    st->loop_cv.notify_all();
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

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGINT, OnSignal);
  std::signal(SIGTERM, OnSignal);

  std::string assets_dir;
  std::string icu_path;
  bool probe_gpu = false;
  bool allow_sw = false;
  size_t win_w = 32;
  size_t win_h = 32;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--probe-gpu") {
      probe_gpu = true;
    } else if (a == "--allow-sw-gpu") {
      allow_sw = true;
    } else if (a.rfind("--assets-dir=", 0) == 0) {
      assets_dir = a.substr(13);
    } else if (a.rfind("--icu-data=", 0) == 0) {
      icu_path = a.substr(11);
    } else if (a.rfind("--width=", 0) == 0) {
      win_w = std::max<size_t>(16, std::stoul(a.substr(8)));
    } else if (a.rfind("--height=", 0) == 0) {
      win_h = std::max<size_t>(16, std::stoul(a.substr(9)));
    }
  }

  EmbedderState st;
  st.platform_thread_id = std::this_thread::get_id();

  if (!InitHeadlessEgl(st, allow_sw || probe_gpu)) {
    std::fprintf(stderr, "[SinhalaGpuEmbedder] ERROR: Could not initialize headless EGL/OpenGL ES context.\n");
    return 41;
  }

  std::fprintf(stderr, "[SinhalaGpuEmbedder] GL_VENDOR=%s\n", st.gl_vendor.c_str());
  std::fprintf(stderr, "[SinhalaGpuEmbedder] GL_RENDERER=%s\n", st.gl_renderer.c_str());
  std::fprintf(stderr, "[SinhalaGpuEmbedder] GL_VERSION=%s\n", st.gl_version.c_str());
  std::fprintf(stderr, "[SinhalaGpuEmbedder] HW_GPU=%d\n", st.is_hw_gpu ? 1 : 0);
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

  if (assets_dir.empty() || icu_path.empty()) {
    std::fprintf(stderr, "Usage: %s --assets-dir=<dir> --icu-data=<path> [--probe-gpu] [--allow-sw-gpu]\n", argv[0]);
    DestroyEgl(st);
    return 2;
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

  // Engine switches: disable Dart debug assertions, VM service, and Impeller
  // (eliminates millions of per-frame Flutter widget debug asserts on 2-vCPU Colab!).
  const char* engine_argv[] = {
      argv[0],
      "--disable-dart-asserts",
      "--disable-vm-service",
      "--disable-service-auth-codes",
      "--enable-impeller=false",
  };

  FlutterProjectArgs proj_args = {};
  proj_args.struct_size = sizeof(FlutterProjectArgs);
  proj_args.assets_path = assets_dir.c_str();
  proj_args.icu_data_path = icu_path.c_str();
  proj_args.command_line_argc = static_cast<int>(sizeof(engine_argv) / sizeof(engine_argv[0]));
  proj_args.command_line_argv = engine_argv;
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
    DestroyEgl(st);
    return 10;
  }
  st.engine = engine;

  res = FlutterEngineRunInitialized(engine);
  if (res != kSuccess) {
    std::fprintf(stderr, "[SinhalaGpuEmbedder] FlutterEngineRunInitialized failed: %d\n", static_cast<int>(res));
    FlutterEngineShutdown(engine);
    DestroyEgl(st);
    return 11;
  }

  // Notify display & initial window metrics (root surface stays tiny; RepaintBoundary.toImage()
  // renders the full 1080x1920 stage directly on the NVIDIA T4 GPU!)
  FlutterEngineDisplay disp = {};
  disp.struct_size = sizeof(FlutterEngineDisplay);
  disp.display_id = 0;
  disp.single_display = true;
  disp.refresh_rate = 120.0;
  disp.width = win_w;
  disp.height = win_h;
  disp.device_pixel_ratio = 1.0;
  FlutterEngineNotifyDisplayUpdate(
      engine, kFlutterEngineDisplaysUpdateTypeStartup, &disp, 1);

  FlutterWindowMetricsEvent metrics = {};
  metrics.struct_size = sizeof(FlutterWindowMetricsEvent);
  metrics.width = win_w;
  metrics.height = win_h;
  metrics.pixel_ratio = 1.0;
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
  DestroyEgl(st);
  return 0;
}
