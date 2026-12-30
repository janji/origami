import CDeviceProbe
import CExactIO
import Darwin
import Foundation
import Metal
import OrigamiEngine
import OrigamiEngineChecks

private let failures = FailureLog()
/// Every failed expectation of the run, in order; checks may record from their own threads.
private final class FailureLog: @unchecked Sendable {
    let lock = NSLock()
    var messages: [String] = []
    func add(_ message: String) {
        lock.lock()
        defer { lock.unlock() }
        messages.append(message)
    }
    var snapshot: [String] {
        lock.lock()
        defer { lock.unlock() }
        return messages
    }
    /// Removes the messages recorded after `count` and returns them (a check turned into a skip).
    func take(after count: Int) -> [String] {
        lock.lock()
        defer { lock.unlock() }
        let taken = Array(messages[count...])
        messages.removeSubrange(count...)
        return taken
    }
}
private func expect(_ condition: @autoclosure () throws -> Bool, file: String = #fileID, line: Int = #line) {
    do { if try !condition() { failures.add("\(file):\(line): expectation failed") } } catch {
        failures.add("\(file):\(line): unexpected error: \(error)")
    }
}
private func expectThrows(_ operation: () throws -> Any, file: String = #fileID, line: Int = #line) {
    do {
        _ = try operation()
        failures.add("\(file):\(line): expected EngineError")
    } catch is EngineError {} catch { failures.add("\(file):\(line): wrong error: \(error)") }
}

func exactReadsRespectOffsetsAndEOFFails() throws {
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: url) }
    let bytes = Data((0..<257).map { UInt8($0 % 256) })
    try bytes.write(to: url)
    let file = try ExactFile(url: url)
    expect(try file.read(offset: 117, length: 99) == bytes.subdata(in: 117..<216))
    expect(try file.read(offset: 257, length: 0).isEmpty)
    expectThrows { try file.read(offset: 250, length: 8) }
    expectThrows { try file.read(offset: -1, length: 1) }
    expectThrows { try file.read(offset: 0, length: -1) }
    expectThrows { try file.read(offset: 0, length: Int.max) }
    try file.validateIdentity()
    let handle = try FileHandle(forWritingTo: url)
    try handle.truncate(atOffset: 64)
    try handle.close()
    expectThrows { try file.validateIdentity() }
    expectThrows { try file.read(offset: 0, length: 257) }
}

/// The script `injectedReader` follows: EINTR on the first call, then 3-byte reads, with EOF or ENXIO on the third.
private struct InjectedRead {
    var calls: Int = 0
    var eof: Bool = false
    var hardFailure: Bool = false
}
nonisolated(unsafe) private let injectedReader: origami_read_fn = { _, buffer, count, offset, context in
    let state = context!.assumingMemoryBound(to: InjectedRead.self)
    state.pointee.calls += 1
    if state.pointee.calls == 1 {
        errno = EINTR
        return -1
    }
    if state.pointee.hardFailure && state.pointee.calls == 3 {
        errno = ENXIO
        return -1
    }
    if state.pointee.eof && state.pointee.calls == 3 { return 0 }
    let amount = min(count, 3)
    for i in 0..<amount { buffer!.storeBytes(of: UInt8((Int(offset) + i) % 256), toByteOffset: i, as: UInt8.self) }
    return amount
}

func shortReadAndEINTRRetryWithoutLosingOffset() {
    var state = InjectedRead()
    var bytes = [UInt8](repeating: 0, count: 13)
    let result = bytes.withUnsafeMutableBytes { output in
        withUnsafeMutablePointer(to: &state) { context in
            origami_pread_exact_with(-1, output.baseAddress, output.count, 7, injectedReader, context)
        }
    }
    expect(result.error_code == 0)
    expect(result.bytes_read == 13)
    expect(state.calls == 6)
    expect(bytes == Array(UInt8(7)...UInt8(19)))
}

func partialReadNeverSucceeds() {
    for hardFailure in [false, true] {
        var state = InjectedRead(eof: !hardFailure, hardFailure: hardFailure)
        var bytes = [UInt8](repeating: 0, count: 13)
        let result = bytes.withUnsafeMutableBytes { output in
            withUnsafeMutablePointer(to: &state) { context in
                origami_pread_exact_with(-1, output.baseAddress, output.count, 7, injectedReader, context)
            }
        }
        expect(result.error_code == (hardFailure ? ENXIO : EIO))
        expect(result.bytes_read == 3)
    }
}

func invalidReadsDoNotInvokeIO() {
    var state = InjectedRead()
    var bytes: UInt8 = 0
    withUnsafeMutablePointer(to: &state) { context in
        expect(origami_pread_exact_with(-1, nil, 1, 0, injectedReader, context).error_code == EINVAL)
        withUnsafeMutablePointer(to: &bytes) {
            expect(origami_pread_exact_with(-1, $0, 1, -1, injectedReader, context).error_code == EINVAL)
            expect(origami_pread_exact_with(-1, $0, 2, Int64.max, injectedReader, context).error_code == EINVAL)
        }
    }
    expect(state.calls == 0)
}

/// An uncached read whose buffer or offset is not 4 KiB-aligned (an expert record into a slot at `index * recordBytes`)
/// is issued in pieces of at most 1 MiB, so it leaves none of the file's pages in the file cache; an aligned one stays whole.
func unalignedUncachedReadsLeaveNoFileCache() throws {
    let piece = Int(ORIGAMI_UNALIGNED_READ_PIECE)
    let length = 1_737_594
    var sizes: [Int] = []
    let recorder: origami_read_fn = { _, _, count, _, context in
        context!.assumingMemoryBound(to: [Int].self).pointee.append(count)
        return count
    }
    let base = UnsafeMutableRawPointer.allocate(byteCount: length + 4 * piece, alignment: 16384)
    defer { base.deallocate() }
    for (shift, offset, whole) in [(16, Int64(0), false), (0, Int64(100), false), (0, Int64(16384), true)] {
        sizes = []
        let result = withUnsafeMutablePointer(to: &sizes) { origami_pread_exact_with(-1, base + shift, length, offset, recorder, $0) }
        expect(result.error_code == 0 && result.bytes_read == length)
        expect(whole ? sizes == [length] : sizes.reduce(0, +) == length && sizes.allSatisfy { $0 <= piece })
    }
    // The same on a real file: written uncached, read through `ExactFile` into an unaligned buffer, none of it cached.
    let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: url) }
    let fileBytes = 4 * piece
    let fd = open(url.path, O_RDWR | O_CREAT | O_TRUNC, 0o600)
    guard fd >= 0 else { throw EngineError("cannot create \(url.path)") }
    defer { close(fd) }
    _ = fcntl(fd, F_NOCACHE, 1)
    for i in 0..<fileBytes { base.storeBytes(of: UInt8(truncatingIfNeeded: i &* 31), toByteOffset: i, as: UInt8.self) }
    guard pwrite(fd, base, fileBytes, 0) == fileBytes, fsync(fd) == 0 else { throw EngineError("cannot write \(url.path)") }
    func residentPages() -> Int {
        guard let map = mmap(nil, fileBytes, PROT_READ, MAP_SHARED, fd, 0), map != MAP_FAILED else { return -1 }
        defer { munmap(map, fileBytes) }
        var flags = [CChar](repeating: 0, count: fileBytes / Int(getpagesize()))
        guard mincore(map, fileBytes, &flags) == 0 else { return -1 }
        return flags.filter { $0 & 1 != 0 }.count
    }
    let before = residentPages()
    let file = try ExactFile(url: url)
    let target = UnsafeMutableRawBufferPointer(start: base + 16, count: length)
    try file.read(offset: 16384, into: target)
    expect((0..<length).allSatisfy { target[$0] == UInt8(truncatingIfNeeded: (16384 + $0) &* 31) })
    expect(before == 0 && residentPages() == 0)
}

func memoryCeilingReservationsAndReleaseAreExact() throws {
    let ledger = try MemoryLedger(ceiling: 1_000, transientMargin: 100)
    let first = try ledger.reserve(bytes: 600, category: "shared")
    let second = try ledger.reserve(bytes: 300, category: "shared")
    expect(ledger.snapshot().reserved == 900)
    expect(ledger.snapshot().categories == ["shared": 900])
    expectThrows { try ledger.reserve(bytes: 1, category: "overflow") }
    expectThrows { try ledger.reserve(bytes: UInt64.max, category: "overflow") }
    try ledger.release(first)
    expect(ledger.snapshot().reserved == 300)
    expect(ledger.snapshot().reservationHighWater == 900)
    expectThrows { try ledger.release(first) }
    // `waitForRelease` wakes at a release made on another thread, and gives up at its bound.
    DispatchQueue.global().asyncAfter(deadline: .now() + 0.05) { try? ledger.release(second) }
    expect(ledger.waitForRelease { reserved, categories in reserved == 0 && categories.isEmpty })
    expect(!ledger.waitForRelease(seconds: 0.05) { reserved, _ in reserved == 1 })
    expectThrows { try MemoryLedger(ceiling: 100, transientMargin: 100) }
}

/// `/v1/status` `memory.owners` (both engines use `ownersReport`): every owner's reservation, summing to `reserved_bytes`,
/// and the part reserved ahead without a buffer.
func memoryOwnersReportSumsToReserved() throws {
    let ledger = try MemoryLedger(ceiling: 2_000, transientMargin: 100)
    _ = try ledger.reserve(bytes: 700, category: "expert_cache")
    _ = try ledger.reserve(bytes: 150, category: "http_buffers")
    _ = try ledger.reserve(bytes: 50, category: "http_buffers")
    _ = try ledger.reserveAllowance(bytes: 300, category: "family-working")
    let memory = ledger.snapshot()
    let report = memory.ownersReport
    let owners = report["owners"] as? [String: UInt64] ?? [:]
    expect(owners == ["expert_cache": 700, "http_buffers": 200, "family-working": 300])
    expect(owners.values.reduce(0, +) == memory.reserved && memory.reserved == 1_200)
    expect(report["owners_without_buffer"] as? [String: UInt64] == ["family-working": 300])
    let json = try JSONSerialization.data(withJSONObject: report, options: .sortedKeys)
    expect(String(decoding: json, as: UTF8.self).contains("\"http_buffers\":200"))
}

func bf16TiesExceptionsAndAllFiniteRoundtrips() {
    expect(BF16.encode(Float(bitPattern: 0x3f80_8000)) == 0x3f80)
    expect(BF16.encode(Float(bitPattern: 0x3f81_8000)) == 0x3f82)
    expect(BF16.encode(-Float.zero) == 0x8000)
    expect(BF16.encode(Float(bitPattern: 0x7f80_0001)) & 0x7fc0 == 0x7fc0)
    for bits in UInt32(0)...UInt32(UInt16.max) {
        let value = BF16.decode(UInt16(bits))
        if !value.isNaN { expect(BF16.encode(value) == UInt16(bits)) }
    }
}

/// A failed check is reported as skipped for the GPU only on a host whose GPU cannot run Origami and only if it used Metal.
func skipsForGPU(gpuProblem: String?, failed: Bool, usedGPU: Bool) -> Bool { gpuProblem != nil && failed && usedGPU }

/// The runner sees device requests from the checks and from inside the engine, and skips only checks that made one.
func gpuSkipsOnlyChecksThatUseMetal() throws {
    let start = origami_metal_device_requests()
    _ = MTLCreateSystemDefaultDevice()
    expect(origami_metal_device_requests() == start + 1)
    _ = try? OrigamiHost.current()
    expect(origami_metal_device_requests() > start + 1)
    expect(skipsForGPU(gpuProblem: "no Metal device", failed: true, usedGPU: true))
    expect(!skipsForGPU(gpuProblem: "no Metal device", failed: true, usedGPU: false))
    expect(!skipsForGPU(gpuProblem: "no Metal device", failed: false, usedGPU: true))
    expect(!skipsForGPU(gpuProblem: nil, failed: true, usedGPU: true))
}

/// Whether a check failed because macOS aborted its GPU work (what `GPURetry` retries for requests): thrown, or in a message.
func gpuInterrupted(thrown: Error?, messages: ArraySlice<String>) -> Bool {
    thrown.map { EngineError.interrupted($0) || GPURetry.isInterruption($0) } ?? false
        || messages.contains { $0.contains("ImpactingInteractivity") || $0.contains("gpu_interrupted") }
}

func gpuInterruptionsAreRecognized() throws {
    expect(gpuInterrupted(thrown: EngineError.fakeInterruption, messages: []))
    expect(gpuInterrupted(thrown: EngineError.gpu("step", EngineError.fakeInterruption), messages: []))
    expect(gpuInterrupted(thrown: nil, messages: ["x: \(EngineError.fakeInterruption)"]))
    expect(!gpuInterrupted(thrown: EngineError("other"), messages: ["file:1: expectation failed"]))
}

let tests: [(String, () throws -> Void)] =
    [
        ("gpu_skips_only_checks_that_use_metal", gpuSkipsOnlyChecksThatUseMetal),
        ("gpu_interruptions_are_recognized", gpuInterruptionsAreRecognized),
        ("followup_admitted_prompt_cache_parity", followupAdmittedPromptCacheParity),
        ("followup_tiny_swap_adaptive_recovery", followupTinySwapAndAdaptiveRecovery),
        ("tool_anchor_marker_boundaries", toolAnchorMarkerBoundaries),
        ("family_tool_anchors", familyToolAnchors),
        ("family_pool_allocation", familyPoolAllocation),
        ("family_adaptive_expert_pools", familyAdaptiveExpertPools),
        ("private_file_replaced_through_link", privateFileReplacedThroughLink),
        ("serving_memory_failure_mapping", servingMemoryFailureMappingPreservesAdmissionReason),
        ("serving_stop_scalar_boundaries", stopSequenceHoldbackMatchesAcrossEveryScalarBoundary),
        ("serving_stop_flush_reasoning", stopSequenceFlushPreservesUnmatchedSuffixAndReasoning),
        ("exact_reads_offsets_mutation_eof", exactReadsRespectOffsetsAndEOFFails),
        ("family_hot_copy_keeper_yields_to_arriving_request", familyHotCopyKeeperYieldsToArrivingRequest),
        ("short_reads_eintr", shortReadAndEINTRRetryWithoutLosingOffset),
        ("partial_read_failure", partialReadNeverSucceeds),
        ("invalid_reads", invalidReadsDoNotInvokeIO),
        ("unaligned_uncached_reads_leave_no_file_cache", unalignedUncachedReadsLeaveNoFileCache),
        ("memory_reservations", memoryCeilingReservationsAndReleaseAreExact),
        ("memory_owners_report", memoryOwnersReportSumsToReserved),
        ("bf16_ties_exceptions_exhaustive", bf16TiesExceptionsAndAllFiniteRoundtrips),
        ("slot_core_size_classes", slotCoreSizeClasses),
        ("hot_copy_set_reads_several_stores", hotCopySetReadsSeveralStores),
        ("hot_copy_keepers_build_two_stores", hotCopyKeepersBuildTwoStores),
        ("hot_copy_places_split_by_speed", hotCopyPlacesSplitBySpeed),
        ("sampler_pinned_golden_256_draws", samplerGoldenMatchesPinnedBaseline),
        ("sampler_ties_and_frontier_replay", samplerThresholdTiesAndCheckpointReplay),
        ("sampler_greedy_matches_full_path", samplerGreedyMatchesFullPath),
        ("request_keepalive_join_release", requestGPUKeepAliveJoinsAndReleases),
        ("request_keepalive_short_register_policy", requestGPUKeepAliveShortPolicy),
        ("request_keepalive_admission", requestGPUKeepAliveAdmission),
        ("tokenizer_tool_message_semantics", tokenizerNormalizationPreservesToolSemantics),
        ("drive_speed_measurement", driveSpeedMeasurement),
        ("drive_speed_saved_reused_stale", driveSpeedSavedReusedStale),
        ("drive_estimate_settling", driveEstimateSettling),
        ("http_bounds_fragmentation", servingHTTPBoundsAndFragmentation),
        ("http_request_lifecycle", httpRequestLifecycleChecks),
        ("http_lifecycle_control_capacity", servingLifecycleAndControlCapacity),
        ("generation_attempt_metrics", generationAttemptMetrics),
        ("family_host_phase_timing", familyHostPhaseTimingChecks),
        ("content_receipt_round_trip", contentReceiptRoundTrip),
        ("content_receipt_changed_incarnations", contentReceiptRejectsChangedIncarnations),
        ("content_receipt_racing_mutation", contentReceiptRejectsRacingMutation),
        ("content_receipt_interrupted_publication", contentReceiptInterruptedPublication),
        ("content_receipt_malformed_input", contentReceiptRejectsMalformedInput),
        ("family_state_chunk_cancellation", familyStateChunkCancellation),
        ("family_state_replacement_preserves_prior", familyStateReplacementPreservesPrior),
        ("family_state_rejects_malformed_sizes", familyStateRejectsMalformedSizes),
        ("family_state_orphan_recovery", familyStateOrphanRecovery),
        ("family_route_trace_bounds_and_ownership", familyRouteTraceBoundsAndOwnership),
        ("http_body_reservation_unwind", servingBodyReservationUntilUnwind),
        ("http_hard_admission_cap", servingHardAdmissionCap),
        ("family_serving_thinking_budget", familyServingThinkingBudgets),
        ("model_incarnation_identity", modelIncarnationsSeparateSameShapeWeights),
        ("earlier_version_identities", earlierVersionIdentities),
        ("family_hot_fallback_source", familyHotFallbackCountsActualSource),
        ("family_masked_index_preserves_scores_and_selection", familyMaskedIndexPreservesScoresAndSelection),
        ("family_lazy_startup_workspace", familyLazyStartupWorkspace),
        ("deepseek_decode_bench_evidence", deepSeekDecodeBenchRejectsInvalidEvidence),
        ("request_validation_tool_history", servingRequestValidationAndToolHistory),
        ("reasoning_tool_stream_fragments", servingReasoningAndNativeToolFragments),
        ("tool_call_grammars_parse", toolCallGrammarsParse),
        ("tool_call_empty_parameter_stands", toolCallEmptyParameterStands),
        ("family_tool_template_round_trip", familyToolTemplateRoundTrip),
        ("template_continuation_round_trip", templateContinuationRoundTrip),
        ("template_tojson_matches_python", templateToJSONMatchesPython),
        ("deepseek_1214_prompts_match_reference", deepSeek1214PromptsMatchReference),
        ("stream_output_budget_usage", servingOutputBudgetAndWireUsage),
        ("server_request_admission_lifetime", servingAdmissionDelayedRetirement),
        ("server_health_ledger", servingHealthAndLedgerLifetime),
        ("loopback_sse_busy_cancel_recovery", servingLoopbackSSEBusyCancellationAndRecovery),
        ("json_nesting_bound_worker_stack", servingJSONNestingBoundOnWorkerStack),
        ("client_errors_nulls_default_budget", servingClientErrorsNullFieldsAndDefaultBudget),
        ("fast_model_id_degraded_status", servingFastModelIDAndDegradedStatus),
        ("keepalive_queue_order_budget_names", servingKeepAliveQueueOrderAndBudgetNames),
        ("reasoning_aliases_server_default", servingReasoningAliasesAndServerDefault),
        ("serving_sampling_defaults", servingSamplingDefaults),
        ("serving_reasoning_override", servingReasoningOverride),
        ("reclamation_wait_bounded_cancellable", reclamationWaitIsBoundedAndCancellable),
        ("thinking_budget_answer_room", servingThinkingBudgetAndAnswerRoom),
        ("status_report_ring_buffer", servingStatusReport),
        ("system_prompt_snapshot_planning", servingSystemPromptSnapshotPlanning),
        ("typed_chat_markers_stay_text", servingTypedChatMarkersStayText),
        ("chat_commands", servingChatCommands),
        ("status_messages_progress", servingStatusMessagesAndProgress),
        ("dashboard_page_route", servingDashboardPage),
        ("plan_small_macs", planSmallMacs),
        ("plan_explicit_memory_target", planExplicitMemoryTarget),
        ("mrope_positions_tables", mropePositionsAndTables),
        ("prompt_image_preprocessing", promptImagePreprocessing),
        ("image_parts_markers", imagePartsBecomeMarkers),
        ("prompt_image_link", promptImageLink),
        ("prompt_image_identity", promptImageIdentity),
        ("gguf_dequantize", ggufDequantize),
        ("model_family_geometry", modelFamilyGeometry),
        ("family_template_thinking", familyTemplateThinking),
        ("family_serving_dial", familyServingDial),
        ("deepseek_prompt_tail", deepSeekPromptTail),
        ("family_expert_pools", familyExpertPools),
        ("family_victim_choice", familyVictimChoice),
        ("family_adopted_guess_cancelled", familyAdoptedGuessCancelled),
        ("family_stale_ticket_rejected", familyStaleTicketRejected),
        ("family_failed_read_never_resident", familyFailedReadNeverResident),
        ("family_pin_lifetime", familyPinLifetime),
        ("family_hedged_read_fires_on_stall", familyHedgedReadFiresOnStall),
        ("family_hedged_read_primary_wins", familyHedgedReadPrimaryWins),
        ("family_hedged_read_both_fail", familyHedgedReadBothFail),
        ("family_hedged_read_exclusions", familyHedgedReadExclusions),
        ("family_hedged_read_arena_exhausted", familyHedgedReadArenaExhausted),
        ("family_hedged_read_prompt_wave", familyHedgedReadPromptWave),
        ("family_hedged_read_estimates", familyHedgedReadEstimates),
        ("family_hedged_read_slow_period", familyHedgedReadSlowPeriod),
        ("family_expert_prefetch", familyExpertPrefetch),
        ("family_spin_wait", familySpinWait),
        ("family_expert_wave", familyExpertWave),
        ("family_wave_admission", familyWaveAdmission),
        ("family_prompt_fallback_distinct_owners", familyPromptFallbackDistinctOwners),
        ("family_prefetch_allocated_fallback", familyPrefetchAllocatedFallback),
        ("family_prefetch_self_cancelled_landing", familyPrefetchSelfCancelledLanding),
        ("family_prefetch_queued_cancel_rereads", familyPrefetchQueuedCancelRereads),
        ("family_expert_shapes", familyExpertShapes),
        ("family_decode_step_finishes_on_cancel", familyDecodeStepFinishesOnCancel),
        ("family_prompt_cancel_keeps_conversation", familyPromptCancelKeepsConversation),
        ("family_request_keepalive_releases", familyRequestKeepAliveReleases),
        ("family_decode_overlap", familyDecodeOverlap),
        ("family_resident_first", familyResidentFirst),
        ("family_read_completion_overlap", familyReadCompletionsOverlap),
        ("family_demand_join_publication", familyDemandJoinPublication),
        ("demand_read_lane_progress", demandReadLaneProgress),
        ("demand_read_lane_mixed_sources", demandReadLaneMixedSources),
        ("family_arrival_errors_join_recover", familyArrivalErrorsJoinAndRecover),
        ("family_bounded_pooling", familyBoundedPooling),
        ("family_pool_checkpoints", familyPoolCheckpoints),
        ("deepseek_block_logits", deepSeekBlockLogits),
        ("family_decode_opens_drive_activity", familyDecodeOpensDriveActivity),
        ("deepseek_generation_block_cache_phase", deepSeekGenerationBlockCachePhase),
        ("family_working_set_phases", familyWorkingSetPhases),
        ("family_scratch_admission", familyScratchAdmission),
        ("family_scratch_pressure_recovery", familyScratchPressureRecovery),
        ("family_scratch_pressure_physical_denial", familyScratchPressurePhysicalDenial),
        ("family_scratch_retirement_recheck", familyScratchRetirementRecheck),
        ("family_scratch_replacement_reuse", familyScratchReplacementReuse),
        ("family_scratch_plan_bounds", familyScratchPlanBounds),
        ("deepseek_engram_bounded_hashes", deepSeekEngramHashesMatchFullHistory),
        ("deepseek_engram_read_bytes_failure", deepSeekEngramReadBytesAndFailure),
        ("family_prompt_read_ahead", familyPromptReadAhead),
        ("family_glm_short_turn_read_ahead", { try familyShortTurnReadAhead(.glm) }),
        ("family_deepseek_short_turn_read_ahead", { try familyShortTurnReadAhead(.deepseek) }),
        ("family_qwen_short_turn_read_ahead", { try familyShortTurnReadAhead(.qwen) }),
        ("family_embedding_rows_batched", familyEmbeddingRowsBatched),
        ("family_glm_cut_memory_leaves", { try familyCutMemoryLeaves(.glm) }),
        ("family_deepseek_cut_memory_leaves", { try familyCutMemoryLeaves(.deepseek) }),
        ("family_cut_after_hung_guess", familyCutAfterHungGuess),
        ("family_command_split", familyCommandSplit),
        ("family_hot_copy", familyHotCopy),
        ("family_read_counters_after_grow", familyReadCountersAfterGrow),
        ("family_status_counters_during_request", familyStatusCountersDuringRequest),
        ("family_copies_on_two_drives", familyCopiesOnTwoDrives),
        ("family_drive_rates_rule", familyDriveRatesRule),
        ("copy_places_follow_speeds", copyPlacesFollowSpeeds),
        ("family_drive_split_outstanding", familyDriveSplitOutstanding),
        ("family_hot_copy_keeper", familyHotCopyKeeper),
        ("family_hot_copy_repair", familyHotCopyRepair),
        ("hot_copy_curve", hotCopyCurve),
        ("usage_counts_decay", usageCountsDecay),
        ("slow_reason_rules", slowReasonRules),
        ("slowed_by_rules", slowedByRules),
        ("reply_speeds", replySpeeds),
        ("slow_reason_family_wait", slowReasonFamilyWait),
        ("request_log_line", requestLogLine),
        ("memory_automatic_follows_free_memory", memoryAutomaticFollowsFreeMemory),
        ("process_memory_names", processMemoryNames),
        ("permission_subject_name", permissionSubjectName),
        ("hot_copy_automatic_size", hotCopyAutomaticSize),
        ("family_warm_start", familyWarmStart),
        ("family_context_file", familyContextFile),
        ("family_state_loan", familyStateLoan),
        ("family_state_resize_admission", familyStateResizeAdmission),
        ("family_start_minimum", familyStartMinimum),
        ("family_second_conversation_after_long_one", familySecondConversationAfterLongOne),
        ("family_glm_serving_restore_matches_live", { try familyServingRestoreMatchesLive(.glm) }),
        ("family_deepseek_serving_restore_matches_live", { try familyServingRestoreMatchesLive(.deepseek) }),
        ("family_qwen_serving_restore_matches_live", { try familyServingRestoreMatchesLive(.qwen) }),
        ("family_glm_exact_never_restores_fast_state", { try familyExactNeverRestoresFastState(.glm) }),
        ("family_deepseek_exact_never_restores_fast_state", { try familyExactNeverRestoresFastState(.deepseek) }),
        ("qwen_family_state", qwenFamilyState), ("qwen_family_memory", qwenFamilyMemory),
        ("qwen_serving_images_tools_and_saves", qwenServingImagesToolsAndSaves),
        ("family_qwen_exact_never_restores_fast_state", { try familyExactNeverRestoresFastState(.qwen) }),
        ("family_startup_admission_boundaries", familyStartupAdmissionBoundaries),
        ("family_expert_slab_admission", familyExpertSlabAdmission),
        ("family_expert_slab_waits_for_reclaim", familyExpertSlabWaitsForReclaim),
        ("family_memory_governor", familyMemoryGovernor),
        ("gguf_quantize_round_trip", ggufQuantizeRoundTrip),
        ("family_converter_real", familyConverterReal),
        ("ggml_matrix_kernels_match_dequantized", ggmlMatrixKernelsMatchDequantized),
        ("ggml_matrix_batch_matches_single", ggmlMatrixBatchMatchesSingle),
        ("ggml_matrix_multi_rows_match_single", ggmlMatrixMultiRowsMatchSingle),
        ("ggml_matrix_wide_rows_match_ggml", ggmlMatrixWideRowsMatchGGML),
        ("prompt_shortener_keeps_and_freezes", promptShortenerKeepsAndFreezes),
        ("prompt_reader_matches_reference", promptReaderMatchesReference),
        ("prompt_reader_keeps_evidence", promptReaderKeepsEvidence),
        ("nemochonk_fused_kernels_match_separate", nemochonkFusedKernelsMatchSeparate),
        ("nemochonk_verify_matches_decode", nemochonkVerifyMatchesDecode),
        // 371-a
        ("nemochonk_decode_routes_once", nemochonkDecodeRoutesOnce),
        ("nemochonk_attend_values_blocks_match", nemochonkAttendValuesBlocksMatch),
        ("family_guess_during_fetch", familyGuessDuringFetch),
        ("request_keepalive_pauses_for_work", requestGPUKeepAlivePausesForWork),
        ("nemochonk_speculation_matches_decode", nemochonkSpeculationMatchesDecode),
        ("nemochonk_quality_levels", nemochonkQualityLevels),
        ("deepseek_verify_matches_decode", deepseekVerifyMatchesDecode),
        ("deepseek_speculation_matches_decode", deepseekSpeculationMatchesDecode),
        ("nemochonk_drafter_matches_reference", nemochonkDrafterMatchesReference),
        ("nemochonk_half_state_kernels_match", nemochonkHalfStateKernelsMatch),
        ("nemochonk_half_state_close_to_f32", nemochonkHalfStateCloseToF32),
        ("family_expert_runs_match_single", familyExpertRunsMatchSingle),
        ("family_kernels_match_reference", familyKernelsMatchReference),
        ("family_index_select_matches_previous", familyIndexSelectMatchesPrevious),
        ("family_index_scores_matches_previous", familyIndexScoresMatchesPrevious),
        ("family_index_scores_tiled_matches", familyIndexScoresTiledMatchesIndexScores),
        ("family_index_scores_tiled8_matches", familyIndexScoresTiled8MatchesIndexScores),
        ("family_attention_heads8_matches_heads", familyAttentionHeads8MatchesHeads),
        ("family_hc_prepare_matches_previous", familyHCPrepareMatchesPrevious),
        // 371-b
        ("family_candidate_blocks_match_previous", familyCandidateBlocksMatchPrevious),
        ("family_attention_heads12_matches_heads6", familyAttentionHeads12MatchesHeads6),
        ("family_logits_digests", familyLogitsDigests),
        ("family_routing_dial", familyRoutingDial),
        ("family_routing_partial_top_k", familyRoutingPartialTopK),
        ("family_reference_logits", familyReferenceLogits),
        ("qwen_gguf_shape_verdict", qwenGGUFShapeVerdict),
        ("hot_copy_free_reserve", hotCopyFreeReserve),
        ("model_format_matrix", modelFormatMatrix),
        ("kernel_profile_request_record", kernelProfileRequestRecord),
        ("serving_image_parts_structure_bound", servingImagePartsAndStructureBound),
        ("serving_wire_translations", servingWireTranslations),
        ("serving_tool_key_order", servingToolKeyOrder),
        ("serving_wire_endpoints", servingWireEndpoints),
        ("serving_request_records", servingRequestRecords),
        ("serving_kernel_profile_record", servingKernelProfileRecord),
        ("serving_keep_sessions", servingKeepSessions),
        ("scheduler_demand_reserves", schedulerDemandHasReservedExecutionAndAdmission),
        ("scheduler_cancellation_join_generations", schedulerCancellationJoinsWritersAndInvalidatesGenerations),
        // 371-c
        ("matrix_stacked_rows_match_single", matrixStackedRowsMatchSingle),
        ("lookup_drafts_match_scan", lookupDraftsMatchScan),
        ("drafted_replies_match_plain", draftedRepliesMatchPlain),
        ("sampled_drafts_match_plain", sampledDraftsMatchPlain),
        ("drafted_reply_cancel_keeps_conversation", draftedReplyCancelKeepsConversation),
        ("drafts_refused_memory_go_on", draftsRefusedMemoryGoOn),
        ("scheduler_drive_failure_accounting", schedulerDriveIsolationFailureAndMetadataAccounting),
        ("scheduler_promotion_byte_limits", schedulerPromotionAndByteLimits),
        ("residency_set_keeps_slabs_until_emptied", residencySetKeepsSlabsUntilEmptied),
        ("malformed_safetensors_headers", malformedSafetensorsHeaders),
        ("malformed_gguf_headers", malformedGGUFHeaders),
        ("tokenizer_template_fallback", tokenizerTemplateFallback),
        ("tokenizer_template_call_as_name", tokenizerTemplateCallAsName),
        ("nemochonk_tokenizer_matches_llama_cpp", nemoChonkTokenizerMatchesLlamaCpp),
        ("nemochonk_vision_matches_llama_cpp", nemoChonkVisionMatchesLlamaCpp),
        ("prompt_cache_read_counter_over_restart", PrefixReuseSelfChecks.readCounterOverRestart),
        ("prompt_cache_read_error_keeps_state", PrefixReuseSelfChecks.readErrorKeepsState),
        ("prompt_cache_conversation_keeps_previous_end", PrefixReuseSelfChecks.conversationKeepsPreviousEnd),
        ("prompt_cache_disk_rules", PrefixReuseSelfChecks.promptCacheDiskRules),
        ("prompt_cache_start_rules", PrefixReuseSelfChecks.promptCacheStartRules),
        ("prompt_cache_unreadable_index_rebuilt", PrefixReuseSelfChecks.unreadableIndexFromSlot),
        ("prompt_cache_unreadable_sibling_index_kept", PrefixReuseSelfChecks.unreadableSiblingIndexKept),
        // 371-d
        ("family_shared_ends", familySharedEnds),
        ("family_glm_shared_end_restore_matches_live", { try familySharedEndRestoreMatchesLive(.glm) }),
        ("family_glm_split_read_is_rounding", { try familySplitReadIsRounding(.glm) }),
        ("family_deepseek_shared_end_restore_matches_live", { try familySharedEndRestoreMatchesLive(.deepseek) }),
        ("family_deepseek_split_read_is_rounding", { try familySplitReadIsRounding(.deepseek) }),
        ("family_qwen_shared_end_restore_matches_live", { try familySharedEndRestoreMatchesLive(.qwen) }),
        ("family_qwen_split_read_is_rounding", { try familySplitReadIsRounding(.qwen) }),
        ("prompt_cache_restore_count", PrefixReuseSelfChecks.restoreCount),
        ("prompt_cache_turn_ends", PrefixReuseSelfChecks.turnEnds),
        ("prompt_cache_adopts_reproduced_canary", PrefixReuseSelfChecks.adoptsReproducedCanary),
        ("prompt_cache_hit_index_write_time", PrefixReuseSelfChecks.hitIndexWriteTime),
        ("prompt_cache_kept_sessions_advance", PrefixReuseSelfChecks.keptSessionsAdvance),
        ("prompt_cache_failed_save_keeps_previous", PrefixReuseSelfChecks.failedSaveKeepsPrevious),
        ("prompt_cache_saves_pause_on_low_disk", PrefixReuseSelfChecks.savesPauseOnLowDisk),
        ("disk_budget_hot_copy_gives_back_for_saves", PrefixReuseSelfChecks.diskBudgetGiveBack),
        ("prompt_cache_restore_reasons", PrefixReuseSelfChecks.restoreReasons),
        ("prompt_cache_dashboard_edits", PrefixReuseSelfChecks.promptCacheEdits),
        ("prompt_cache_canary_shared_by_builds", PrefixReuseSelfChecks.canarySharedByBuilds),
        ("prompt_cache_canary_at_stop", PrefixReuseSelfChecks.canaryAtStop),
        ("prompt_cache_frontiers_off_exfat", PrefixReuseSelfChecks.frontiersOffExFAT),
        ("prompt_cache_canary_refused_and_older_folders", PrefixReuseSelfChecks.canaryRefusedAndOlderFolders),
        ("prompt_cache_adopts_earlier_key", PrefixReuseSelfChecks.adoptsEarlierKey),
        ("prompt_cache_canary_opens_for_saves", PrefixReuseSelfChecks.canaryOpensForSaves),
        ("reply_text_matches_whole_decode", replyTextMatchesWholeDecode),
        ("sampler_matches_full_sort_reference", samplerMatchesFullSortReference),
        ("sampler_fallback_penalty_and_nan", samplerFallbackKeepsPenaltyAndRefusesNaN),
        // 371-e
        ("memory_cut_fits_the_signal", memoryCutFitsTheSignal),
        ("memory_start_regrows_at_once", memoryStartRegrowsAtOnce),
        ("memory_status_follows_free_memory", memoryStatusFollowsFreeMemory),
        ("memory_prompt_leaves_context_files", memoryPromptLeavesContextFiles),
        ("context_grows_through_its_saved_state", contextGrowsThroughItsSavedState),
        ("sampler_frequency_penalty_by_hand", samplerFrequencyPenaltyByHand),
        ("sampler_sparse_matches_full_path", samplerSparseMatchesFullPath),
        ("serving_stop_literal_match", stopSequenceMatchesLiterally),
        ("vision_npy_header_versions", visionNpyHeaderVersions),
        ("prompt_image_formats_size_redirects", promptImageFormatsSizeAndRedirects),
        ("prompt_image_links_refuse_internal_addresses", promptImageLinksRefuseInternalAddresses),
        ("serving_cross_origin_requests_refused", servingCrossOriginRequestsRefused),
        ("serving_api_key_required", servingAPIKeyRequired),
        ("serving_structure_bound_on_every_wire", servingStructureBoundOnEveryWire),
        ("serving_connection_cap_answers_503", servingConnectionCapAnswers503),
        ("serving_forget_waits_for_the_slot", servingForgetWaitsForTheSlot),
        ("serving_cancelled_request_recorded", servingCancelledRequestRecorded),
        ("http_relay_stalled_reader_cancels", httpRelayStalledReaderCancels),
        ("prompt_cache_ignored_ownership_saves_off", promptCacheIgnoredOwnershipSavesOff),
        ("serving_wire_error_shapes_and_responses_echo", servingWireErrorShapesAndResponsesEcho),
        ("serving_tool_call_text_without_declared_tools", servingToolCallTextWithoutDeclaredTools),
        // 371-f
        ("drive_activity_prompt_apart", driveActivityPromptApart),
        ("family_refused_guess_asked_for", familyRefusedGuessAskedFor),
        ("hot_copy_demand_from_memory", hotCopyDemandFromMemory),
        ("family_records_for_the_copy_from_memory", familyRecordsForTheCopyFromMemory),
        ("hot_copy_lent_serves_as_it_is", hotCopyLentServesAsItIs),
        ("family_embedding_rows_kept", familyEmbeddingRowsKept),
        ("family_routing_prefer", familyRoutingPrefer),
        ("prefer_margin_request_field", preferMarginRequestField),
        ("synthetic_prefer_replies", syntheticPreferReplies),
        ("serving_request_limits_named", servingRequestLimitsNamed),
        ("serving_failure_codes", servingFailureCodes),
        ("serving_gpu_interrupted_answers_503", servingGPUInterruptedAnswers503),
        ("serving_many_requests_queue", servingManyRequestsQueue),
        ("prompt_cache_unreadable_index_second_server", promptCacheUnreadableIndexAndSecondServer),
        ("prompt_cache_removes_other_model_folders", promptCacheRemovesOtherModelFolders),
        ("wired_memory_policy_limits", wiredMemoryPolicyLimits),
        ("wired_memory_policy_validation", wiredMemoryPolicyValidation),
        ("memory_explicit_target_policy", memoryExplicitTargetPolicy),
        ("memory_growth_pressure_recovery", memoryGrowthPressureRecovery),
        ("memory_live_pressure_reads", memoryLivePressureReads),
        ("physical_admission_lazy_owners", physicalAdmissionCountsLazyOwnersAndAllowances),
        ("physical_admission_concurrent_recovery", physicalAdmissionConcurrentReservationsAndRecovery),
        ("physical_admission_released_pages", physicalAdmissionReleasedPagesAreNotOverhead),
        ("memory_cut_takes_nothing_and_regain", memoryCutsThatTakeNothingAndRegain),
        ("memory_measured_start_grows_with_free_memory", memoryMeasuredStartGrowsWithFreeMemory),
        // 371-g
        ("stream_ending_tells_a_cut_stream", streamEndingTellsACutStream),
        ("wire_unknown_blocks_become_notes", wireUnknownBlocksBecomeNotes),
        ("wire_tool_arguments_keep_key_order", wireToolArgumentsKeepKeyOrder),
        ("wire_retry_header_and_load_seconds", wireRetryHeaderAndLoadSeconds),
        ("serving_send_ahead", servingSendAhead),
        ("family_adaptive_prefetch_policy", familyAdaptivePrefetchPolicy),
        ("family_slab_wiring_lifetime", familySlabWiringLifetime),
        ("family_pressure_prefetch_floor", familyPressurePrefetchAndFloor),
        ("family_actual_workspace_ownership", familyActualWorkspaceOwnership),
        ("family_queued_prefetch_owner_teardown", familyQueuedPrefetchOwnerTeardown),
        ("memory_pressure_recovery_policy", memoryPressureRecoveryPolicy),
        ("memory_swap_recovery_policy", memorySwapRecoveryPolicy),
        ("memory_hard_footprint_policy", memoryHardFootprintPolicy),
        ("memory_automatic_ledger_policy", memoryAutomaticAndLedgerPolicy),
        ("memory_explicit_held_level_policy", memoryExplicitHeldLevelPolicy),
        ("memory_held_level_quiet_recovery", memoryHeldLevelQuietRecovery),
        ("memory_kept_level_caps_regrowth", memoryKeptLevelCapsRegrowth),
        ("memory_limit_advice", memoryLimitAdvice),
        ("memory_deficit_counts_cuts", memoryDeficitCountsCuts),
        ("available_memory_counts_speculative_once", availableMemoryCountsSpeculativePagesOnce),
        ("available_memory_invalid_counters", availableMemoryRejectsInvalidCounters),
        // 371-h
        ("qwen_decode_waits", qwenDecodeWaits),
        ("self_tuning_staleness", selfTuningStaleness),
        ("self_tuning_memory_calibration", selfTuningMemoryCalibration),
        ("self_tuning_memory_staleness", selfTuningMemoryStaleness),
        ("memory_budget_learned_from_history", memoryBudgetLearnedFromHistory),
        ("family_scratch_compaction_ownership", familyScratchCompactionOwnership),
        ("family_status_boundary_snapshots", familyStatusBoundarySnapshots),
        ("family_scratch_compaction_parity", familyScratchCompactionParity),
    ] + qualityDialChecks() + modelSchedulerChecks() + teacherQualityChecks() + upgradePolicyChecks()
    + httpIngressPolicyChecks() + familyShrinkChecks() + hotCopyRefreshChecks() + hotCopyShareChecks() + hotCopyInPlaceChecks()
    + httpMetricsShutdownChecks()
    + familyPrefetchObservationChecks() + syntheticModelChecks() + deepSeekVisionChecks() + qwenVisionChecks() + familyExpertVariantChecks()
    + boundedWaitChecks() + modelDriveChecks()
    + jsonModeChecks() + arithmeticDigestChecks()
    + modelRefreshChecks() + idleRefreshChecks() + familyOverlapChecks()
    + slowDriveReadsChecks() + diskBudgetCapChecks() + downloadRefusalChecks()
    + fuzzReplayChecks() + sessionWireChecks()
// With no arguments every check runs. `--only a,b` runs the named checks for a quick loop; its report says
// "scope": "selected", so it never stands in for the full run.
var arguments = Array(CommandLine.arguments.dropFirst())
// `--no-gpu` (first, before `--only`): the run sees no Metal device, as a GPU-less CI runner does.
if arguments.first == "--no-gpu" {
    origami_hide_metal_device()
    arguments.removeFirst()
}
var selectedTests = tests
if arguments.first == "--encode-request" {
    do { try await encodeBenchmarkRequest(Array(arguments.dropFirst())) } catch {
        FileHandle.standardError.write(Data("\(error)\n".utf8))
        exit(1)
    }
    exit(0)
}
if arguments.first == "--bench-deepseek-decode" {
    do { try deepSeekDecodeBench(Array(arguments.dropFirst())) } catch {
        FileHandle.standardError.write(Data("\(error)\n".utf8))
        exit(1)
    }
    exit(0)
}
if arguments.first == "--bench-sampler" {
    do { try samplerBench(Array(arguments.dropFirst())) } catch {
        FileHandle.standardError.write(Data("\(error)\n".utf8))
        exit(1)
    }
    exit(0)
}
if arguments.first == "--bench-gpu-gap" {
    do { try gpuGapBench(Array(arguments.dropFirst())) } catch {
        FileHandle.standardError.write(Data("\(error)\n".utf8))
        exit(1)
    }
    exit(0)
}
if arguments.first == "--bench-family-prefill" {
    do { try familyPrefillBench(Array(arguments.dropFirst())) } catch {
        FileHandle.standardError.write(Data("\(error)\n".utf8))
        exit(1)
    }
    exit(0)
}
if arguments.first == "--fuzz" { fuzzMain(Array(arguments.dropFirst())) }
if arguments == ["--list"] {
    print(tests.map(\.0).joined(separator: "\n"))
    exit(0)
}
if arguments.first == "--bench-family-masked-index" {
    do { try familyMaskedIndexBenchmark() } catch {
        FileHandle.standardError.write(Data("\(error)\n".utf8))
        exit(1)
    }
    exit(0)
}
if !arguments.isEmpty {
    guard arguments.count == 2, arguments[0] == "--only" else {
        FileHandle.standardError.write(
            Data(
                "Usage: engine-checks [--no-gpu] [--only name,name,...] | --list | --fuzz <target> ... | --bench-deepseek-decode <shard1.gguf> [contexts] [read µs and mode] [options] [read file]\n"
                    .utf8))
        exit(64)
    }
    let names = arguments[1].split(separator: ",", omittingEmptySubsequences: false).map(String.init)
    let available = Set(tests.map { $0.0 })
    guard !names.isEmpty, Set(names).count == names.count, names.allSatisfy({ available.contains($0) }) else {
        FileHandle.standardError.write(Data("Unknown, empty or duplicate standalone check name\n".utf8))
        exit(64)
    }
    selectedTests = tests.filter { names.contains($0.0) }
}
// On a host whose GPU cannot run Origami's kernels (no Metal device, or not Apple7 with unified memory, as on CI
// virtual machines) a check that fails after asking for a Metal device is reported as skipped with the reason and its
// error. A check that never asked for one fails as on any other host.
let gpuProblem: String? = {
    guard let device = MTLCreateSystemDefaultDevice() else { return "no Metal device" }
    do {
        _ = try ModelContract.validate(device: device)
        return nil
    } catch { return "\(error)" }
}()
var results: [[String: Any]] = []
for (name, body) in selectedTests {
    let before = failures.snapshot.count
    let deviceRequests = origami_metal_device_requests()
    let start = DispatchTime.now().uptimeNanoseconds
    var skipped: String?
    var rerun = false
    while true {
        var thrown: Error?
        do { try body() } catch let error as FixtureUnavailable { skipped = error.description } catch {
            thrown = error
            failures.add("\(name): \(error)")
        }
        // macOS can abort a command buffer when the display needs the GPU: run such a check once more.
        guard gpuInterrupted(thrown: thrown, messages: failures.snapshot[before...]), !rerun else { break }
        rerun = true
        FileHandle.standardError.write(Data("\(name): run again after a GPU interruption: \(failures.take(after: before))\n".utf8))
    }
    // Process-wide GPU-wait state (`GPUWait`) is a check's to restore: a lost device or a fake left armed would fail
    // or slow every later check.
    if GPUWait.lost || GPUWait.injectedLeft > 0 || GPUWait.onLost != nil {
        failures.add("\(name): left GPUWait lost, armed or hooked")
        GPUWait.inject([])
        GPUWait.recover()
        GPUWait.onLost = nil
    }
    let usedGPU = origami_metal_device_requests() > deviceRequests
    if skipped == nil, skipsForGPU(gpuProblem: gpuProblem, failed: failures.snapshot.count > before, usedGPU: usedGPU) {
        skipped = "needs an Apple-silicon GPU (\(gpuProblem!)); failed with: " + failures.take(after: before).joined(separator: "; ")
    }
    results.append([
        "name": name, "passed": before == failures.snapshot.count, "skipped": skipped ?? false, "rerunAfterGPUInterruption": rerun,
        "milliseconds": Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000,
    ])
}
let report: [String: Any] = [
    "schema": "origami-engine-checks-v1", "testCount": selectedTests.count,
    "availableTestCount": tests.count, "scope": arguments.isEmpty ? "all" : "selected",
    "failureCount": failures.snapshot.count, "skippedCount": results.filter { $0["skipped"] is String }.count,
    "failures": failures.snapshot, "tests": results, "gpuProblem": gpuProblem ?? NSNull(),
    "measurements": CheckFixtures.measurements,
    "framework": "standalone Swift (Testing and XCTest unavailable in installed CLT)",
]
FileHandle.standardOutput.write(try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]))
print()
exit(failures.snapshot.isEmpty ? 0 : 1)
