#pragma once

// Included at the end of vge_base.hpp: the main() of every example.

#ifdef __EMSCRIPTEN__
#include <emscripten/emscripten.h>
#endif

// std
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace vge {

// Creates the example up to the point where the render loop can start. Returns
// null and sets the exit code if the command line asks for that (--help, or an
// error in it).
template <typename Example, typename Options>
std::unique_ptr<Example> createExample(int argc, char** argv,
                                       const std::optional<Options>& opts,
                                       int& exitCode) {
  auto example = std::make_unique<Example>();
  CLI::App app;
  example->setupCommandLineParser(app);
  try {
    if (argc == 2)  // for vscode launch
      app.parse(std::string(argv[1]));
    else
      app.parse(argc, argv);
  } catch (const CLI::ParseError& e) {
    exitCode = app.exit(e);
    return nullptr;
  }
  example->setOptions(opts);
  example->initVulkan();
  example->prepare();
  return example;
}

#ifdef __EMSCRIPTEN__

// main() has to return for the browser to go on, so everything lives here.
template <typename Example, typename Options>
struct WebRun {
  std::vector<std::string> args;
  std::vector<char*> argv;
  std::optional<Options> opts;
  std::unique_ptr<Example> example;

  bool create() {
    int exitCode = 0;
    example = createExample<Example, Options>(static_cast<int>(argv.size()),
                                              argv.data(), opts, exitCode);
    if (example) example->beginRenderLoop();
    return example != nullptr;
  }
  static void frame(void* self) {
    auto& run = *static_cast<WebRun*>(self);
    try {
      if (run.example->renderFrame()) return;
      run.example->endRenderLoop();
      if (run.example->restart) {
        run.opts = run.example->opts;
        run.example.reset();
        if (run.create()) return;
      }
      // Otherwise it stays, or its last frame would disappear from the page.
    } catch (const std::exception& e) {
      std::cerr << e.what() << std::endl;
    }
    emscripten_cancel_main_loop();
  }
};

template <typename Example, typename Options>
int runExample(int argc, char** argv) {
  static WebRun<Example, Options> run;
  run.args.assign(argv, argv + argc);
  for (std::string& arg : run.args) run.argv.push_back(arg.data());
  try {
    if (!run.create()) return EXIT_FAILURE;
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return EXIT_FAILURE;
  }
  emscripten_set_main_loop_arg(WebRun<Example, Options>::frame, &run, 0, false);
  return EXIT_SUCCESS;
}

#else

template <typename Example, typename Options>
int runExample(int argc, char** argv) {
  try {
    std::optional<Options> opts;
    while (true) {
      int exitCode = 0;
      auto example =
          createExample<Example, Options>(argc, argv, opts, exitCode);
      if (!example) return exitCode;
      example->renderLoop();
      if (!example->restart) break;
      opts = example->opts;
    }
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return EXIT_FAILURE;
  }
  // 2: ran, but with validation errors
  return vgeu::getValidationErrorCount() ? 2 : EXIT_SUCCESS;
}

#endif
}  // namespace vge

#define VULKAN_EXAMPLE_MAIN()                                          \
  int main(int argc, char** argv) {                                    \
    return vge::runExample<vge::VgeExample, vge::Options>(argc, argv); \
  }
