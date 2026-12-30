// engine.h - the engine for the server: nano/ behind the interface's Engine.
#pragma once

#include <memory>

#include "kernel/cache_trace.h"
#include "kernel/vision.h"
#include "nano/engine.h"
#include "nano/log.h"
#include "sdk/api/kernel.h"

namespace nano5 {

// What this engine can do itself, besides pictures: those it can when the image encoder is loaded.
inline constexpr nibbler::Abilities kAbilities = {
    .ends_thinking = true, .grammar = true, .logprobs = true, .one_call = true, .tools = true, .turns = true};

// `vision` null: without pictures. `trace` null: none. `log`: where the engine's lines go as long as it lives, its end
// included; null: stderr. `front` outlives the engine.
nibbler::Result<std::unique_ptr<nibbler::Engine>> open_engine(fp4::nano::EngineOptions settings, const nibbler::Front& front,
                                                              std::unique_ptr<Vision> vision,
                                                              std::unique_ptr<CacheTrace> trace = nullptr,
                                                              std::unique_ptr<fp4::LogTo> log = nullptr);

}  // namespace nano5
