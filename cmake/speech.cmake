# cmake/speech.cmake - speech in and out beside the text model, and its tests.
# Included from the top-level CMakeLists.txt at its place in the order.

# the host half: log-mel rows, clips and transcripts, and the speech detector
add_library(speech_host STATIC src/speech/ear/clip.cpp src/speech/ear/log_mel.cpp src/speech/ear/transcript.cpp
            src/speech/vad/vad.cpp)
target_include_directories(speech_host PUBLIC include src/speech/ear)
target_link_libraries(speech_host PUBLIC tokenizer model_file PRIVATE json warnings)
add_library(speech STATIC src/speech/kernels.cu src/speech/ear/ear_kernels.cu src/speech/weights.cpp
            src/speech/ear/ear.cpp src/speech/ear/network.cpp
            src/speech/mouth/codec.cpp src/speech/mouth/mouth.cpp src/speech/mouth/network.cpp
            src/speech/mouth/phrase.cpp src/speech/mouth/stack.cpp
            src/speech/worker.cpp)
target_compile_options(speech PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--extended-lambda>)
target_include_directories(speech PUBLIC include PRIVATE ${_gpu_include_directories})
target_link_libraries(speech PUBLIC speech_host kernels model_file PRIVATE engine_session window_gemm warnings ${_gpu_runtime_target})

if(BUILD_TESTING)
  # the log-mel rows, the cutting of recordings, the prompt and the tokens as text against the reference's
  add_executable(ear_text_test tests/speech/ear_text_test.cpp)
  target_link_libraries(ear_text_test PRIVATE speech_host warnings)
  basalt_cpu_test(NAME ear_text_test COMMAND ear_text_test)
  # what the start's dry run counts for speech on the card, over a made-up pack (CPU only)
  add_executable(speech_card_bytes_test tests/speech/card_bytes_test.cpp)
  target_include_directories(speech_card_bytes_test PRIVATE tests/core)
  target_link_libraries(speech_card_bytes_test PRIVATE speech warnings)
  basalt_cpu_test(NAME speech_card_bytes_test COMMAND speech_card_bytes_test)
  set_tests_properties(speech_card_bytes_test PROPERTIES TIMEOUT 60)
  # the plain CPU network, the reference of the parity programs below
  add_library(ear_cpu STATIC tests/speech/ear_cpu.cpp)
  target_include_directories(ear_cpu PUBLIC tests/speech PRIVATE src/vision)
  target_link_libraries(ear_cpu PUBLIC speech_host artifact vision_core PRIVATE warnings)
  # it against the reference implementation's stages (needs the weights and tests/speech/ear_reference.py's output; run by hand)
  add_executable(ear_cpu_parity tests/speech/ear_cpu_parity.cpp)
  target_link_libraries(ear_cpu_parity PRIVATE ear_cpu warnings)
  # the speech detector against the original's probabilities (CPU; needs a speech pack and tests/speech/vad_reference.py's
  # output; run by hand)
  add_executable(vad_parity tests/speech/vad_parity.cpp)
  target_link_libraries(vad_parity PRIVATE speech_host warnings)
  # the network's own kernels against plain loops on random rows (GPU, synthetic, no model)
  add_executable(ear_kernels_parity tests/speech/ear_kernels_parity.cpp)
  target_include_directories(ear_kernels_parity PRIVATE src/speech ${_gpu_include_directories})
  target_link_libraries(ear_kernels_parity PRIVATE speech warnings ${_gpu_runtime_target})
  basalt_gpu_test(NAME ear_kernels_parity COMMAND ear_kernels_parity)
  set_tests_properties(ear_kernels_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the kernels the speech models share, and their int8 products, against plain loops (GPU, synthetic, no model)
  add_executable(speech_kernels_parity tests/speech/speech_kernels_parity.cpp)
  target_include_directories(speech_kernels_parity PRIVATE src/speech ${_gpu_include_directories})
  target_link_libraries(speech_kernels_parity PRIVATE speech window_gemm warnings ${_gpu_runtime_target})
  basalt_gpu_test(NAME speech_kernels_parity COMMAND speech_kernels_parity)
  set_tests_properties(speech_kernels_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)
  # the network and the whole of Ear against the reference implementation (needs a speech pack; run by hand)
  add_executable(ear_cuda_parity tests/speech/ear_cuda_parity.cpp)
  target_include_directories(ear_cuda_parity PRIVATE src/speech ${_gpu_include_directories})
  target_link_libraries(ear_cuda_parity PRIVATE speech warnings ${_gpu_runtime_target})
  # the text-to-speech model's stages against its original code (needs a speech pack and tests/speech/mouth_reference.py's
  # output; run by hand)
  add_executable(mouth_parity tests/speech/mouth_parity.cpp)
  target_include_directories(mouth_parity PRIVATE src/speech ${_gpu_include_directories})
  target_link_libraries(mouth_parity PRIVATE speech warnings ${_gpu_runtime_target})
endif()
