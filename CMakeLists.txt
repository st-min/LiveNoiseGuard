cmake_minimum_required(VERSION 3.22)

set(AMPRETURN_MACOS_DEPLOYMENT_TARGET "26.2" CACHE STRING "Minimum macOS deployment target")
set(CMAKE_OSX_DEPLOYMENT_TARGET "${AMPRETURN_MACOS_DEPLOYMENT_TARGET}" CACHE STRING "Minimum macOS deployment target" FORCE)

project(AmpReturnNoiseFix VERSION 0.1.0)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_subdirectory(JUCE)

juce_add_plugin(AmpReturnNoiseFix
    COMPANY_NAME "SeungminBaek"
    BUNDLE_ID    com.seungmin.AmpReturnNoiseFix
    IS_SYNTH     FALSE
    NEEDS_MIDI_INPUT  FALSE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT    FALSE
    COPY_PLUGIN_AFTER_BUILD TRUE
    PLUGIN_MANUFACTURER_CODE SMin
    PLUGIN_CODE Arno
    FORMATS VST3 AUv3 Standalone
    PRODUCT_NAME "AmpReturnNoiseFix")

set(SRC
	Source/PluginProcessor.cpp
	Source/PluginProcessor.h
	Source/PluginEditor.cpp
	Source/PluginEditor.h
	Source/dsp/IProcessingBackend.h
	Source/dsp/FeatureState.h
	Source/dsp/FeatureExtractor.h
	Source/dsp/ModeRecommender.h
	Source/dsp/RecommendationState.h
	Source/dsp/ProcessingMode.h
	Source/dsp/RoutingMode.h
	Source/dsp/SpectralSuppressionCore.h
	Source/dsp/EvaluationTelemetryLogger.h
	Source/backends/ProfileEnergyGate.h
	Source/backends/HumSafeBackend.h
	Source/backends/HissSafeBackend.h
	Source/backends/TailSafeBackend.h
	Source/backends/BalancedBackend.h
	Source/dsp/Gate.h
	Source/dsp/HPF.h
	Source/dsp/Limiter.h
	Source/dsp/Meter.h
)

source_group(TREE ${CMAKE_CURRENT_LIST_DIR}/Source FILES ${SRC})

juce_generate_juce_header(AmpReturnNoiseFix)
target_sources(AmpReturnNoiseFix PRIVATE ${SRC})

target_link_libraries(AmpReturnNoiseFix PRIVATE
    juce::juce_audio_utils
    juce::juce_dsp)

target_compile_definitions(AmpReturnNoiseFix PRIVATE
    JUCE_VST3_CAN_REPLACE_VST2=0
    JUCE_IGNORE_VST3_MISMATCHED_PARAMETER_ID_WARNING=1
)

# ──────────────────────────────────────────────────────────────────────────────
# Offline renderer — headless command-line render tool.
# Shares DSP sources with the plugin; does not compile PluginEditor.
# Build: cmake --build build --config Release --target AmpReturnNoiseFix_Renderer
# ──────────────────────────────────────────────────────────────────────────────
set(SRC_RENDERER
    Source/PluginProcessor.cpp
    Source/PluginProcessor.h
    Source/dsp/IProcessingBackend.h
    Source/dsp/FeatureState.h
    Source/dsp/FeatureExtractor.h
    Source/dsp/ModeRecommender.h
    Source/dsp/RecommendationState.h
    Source/dsp/ProcessingMode.h
    Source/dsp/RoutingMode.h
    Source/dsp/SpectralSuppressionCore.h
    Source/dsp/EvaluationTelemetryLogger.h
    Source/backends/ProfileEnergyGate.h
    Source/backends/HumSafeBackend.h
    Source/backends/HissSafeBackend.h
    Source/backends/TailSafeBackend.h
    Source/backends/BalancedBackend.h
    Source/dsp/Gate.h
    Source/dsp/HPF.h
    Source/dsp/Limiter.h
    Source/dsp/Meter.h
    Source/Renderer/offline_renderer.cpp
)

add_executable(AmpReturnNoiseFix_Renderer ${SRC_RENDERER})

# juce_generate_juce_header only works with juce_add_* targets.
# Reuse the JuceHeader.h generated for the plugin target, and depend on
# AmpReturnNoiseFix_SharedCode to guarantee header generation runs first.
target_include_directories(AmpReturnNoiseFix_Renderer PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/Source"
    $<TARGET_PROPERTY:AmpReturnNoiseFix,JUCE_GENERATED_SOURCES_DIRECTORY>)
# Build ordering: AmpReturnNoiseFix_Standalone generates JuceHeader.h as a
# build phase; building it first guarantees the header exists when the renderer
# compiles.  In practice, a full Release build satisfies this automatically.
add_dependencies(AmpReturnNoiseFix_Renderer AmpReturnNoiseFix_Standalone)

target_compile_definitions(AmpReturnNoiseFix_Renderer PRIVATE
    RENDERER_BUILD=1
    JUCE_USE_CURL=0
    JUCE_WEB_BROWSER=0
    JUCE_MODAL_LOOPS_PERMITTED=0)

target_link_libraries(AmpReturnNoiseFix_Renderer PRIVATE
    juce::juce_audio_utils
    juce::juce_dsp)

# --- Add Mic permission string to Standalone app Info.plist on macOS ---
if (APPLE)
    # Keep generated Xcode targets on the known-good deployment target even when
    # the installed macOS SDK moves ahead.
    set_target_properties(AmpReturnNoiseFix PROPERTIES
        OSX_DEPLOYMENT_TARGET "${AMPRETURN_MACOS_DEPLOYMENT_TARGET}"
        XCODE_ATTRIBUTE_MACOSX_DEPLOYMENT_TARGET "${AMPRETURN_MACOS_DEPLOYMENT_TARGET}"
    )

    function(ampreturn_configure_macos_bundle target_name)
        if(TARGET ${target_name})
            set_target_properties(${target_name} PROPERTIES
                OSX_DEPLOYMENT_TARGET "${AMPRETURN_MACOS_DEPLOYMENT_TARGET}"
                XCODE_ATTRIBUTE_MACOSX_DEPLOYMENT_TARGET "${AMPRETURN_MACOS_DEPLOYMENT_TARGET}"
            )
            add_custom_command(TARGET ${target_name} PRE_LINK
                COMMAND ${CMAKE_COMMAND} -E remove_directory "$<TARGET_BUNDLE_CONTENT_DIR:${target_name}>/_CodeSignature"
                COMMAND /bin/sh -c "if [ -e \"$1\" ]; then /usr/bin/xattr -cr \"$1\"; fi" _ "$<TARGET_BUNDLE_DIR:${target_name}>"
                VERBATIM
            )
        endif()
    endfunction()

    ampreturn_configure_macos_bundle(AmpReturnNoiseFix_Standalone)
    ampreturn_configure_macos_bundle(AmpReturnNoiseFix_VST3)
    ampreturn_configure_macos_bundle(AmpReturnNoiseFix_AUv3)

    # JUCE가 Standalone 타깃을 AmpReturnNoiseFix_Standalone 로 만듦
    set(STANDALONE_PLIST "$<TARGET_BUNDLE_CONTENT_DIR:AmpReturnNoiseFix_Standalone>/Info.plist")
    add_custom_command(TARGET AmpReturnNoiseFix_Standalone POST_BUILD
        COMMAND /usr/libexec/PlistBuddy -c "Add :NSMicrophoneUsageDescription string AmpReturnNoiseFix needs microphone access to process your guitar input."
                                        "${STANDALONE_PLIST}" || true
        COMMAND /usr/libexec/PlistBuddy -c "Set :NSMicrophoneUsageDescription AmpReturnNoiseFix needs microphone access to process your guitar input."
                                        "${STANDALONE_PLIST}" || true
        VERBATIM
    )
endif()
