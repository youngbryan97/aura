# Where Aura's code asks her model, before any of it was changed

Taken on 30 November 2026 from 070ace2ad, the revision of the checkout her running process (begun 18:51:06) starts from.
Aura asked for it: which of these are control and which only consult, and which of the control ones were live and which
were silently falling back. It also answers whether her integrity guard was watching anything.

It was made by `tools/what_her_model_is_asked_for.py --json --root <a checkout of 070ace2ad>`. Every ask is in
[the data](HER_MODEL_ROUTING_MAP_2026-11-30.json). It holds places in the code, and nothing anybody said.

Counts given to Bryan earlier that evening, 295 asks and 114 that decide in what is reached, were of a copy with changes
in it. These are the ones for what she was running.

## What was found

| | All | In modules her runtime reaches |
|---|---|---|
| Asks | 299 | 263 |
| Control: the answer chooses, scores or fills something in | 138 | 117 |
| Consult-only, as far as this can see | 161 | 146 |

Of the 117 control asks that are reached, where asking fails 71 go on with something else and say so,
**22 go on with something else and say it nowhere a warning would be seen**, and 24 pass the failure to their
caller, which may do either.

## What this does not say

- **Which were live, and which were falling back.** Nothing she keeps says that of each ask. "Reached" means that her
  runtime's imports, or the loading of her skills, lead to the module, not that the ask was ever made. "Silent" is what
  the code would do, not that it did it. This needs a record made as she runs. Until there is one, it is not known.
- What is done with an empty answer. That is no failure to ask, and it is not counted above.
- Where an answer goes once it leaves the function that asked. Some listed as consult-only may decide something there.
- That each control ask is a fault. The answer may be checked before it is used. Of 12 looked at by hand, chosen for what
  they might do and not at random, 8 decided something and 4 did not.
- Asks made under a name the tool does not know, which are missed.

## Her integrity guard

`core/sovereignty/integrity_guard.py` asks no model anything. It is code that runs, and it watches less than its name
and its log line say. This is read from the code at that revision, and from a count of fixed log phrases.

- It was started 124 times and stopped 119 times since the part of the log that may be read begins. None of its alarms
  or errors was logged. That does not show that its checks worked. One that passes logs nothing, and one that cannot
  look at her process lowers no score and logs at debug. The line "Integrity Guard ACTIVE" is logged before the first
  check.
- Its file check asks whether three files are there. They are. It does not look at what is in them, so it cannot tell
  whether one was changed.
- Its debugger check looks for four names among her process and what started it. One that attaches from elsewhere is
  not among those.
- It says "secure" before its first check, and when it could not look at her process. It can say it is active when its
  loop has died: that is read from a flag, and not from the loop.
- A debugger alone scores 0.5, and it halts below 0.3. So one alone never halts anything, though a comment says it does.
- It does look at messages, where they are handled in `core/orchestrator/mixins/incoming_logic.py`, for three fixed
  phrases. Where that look fails, the message goes through.
- **Its alarm reaches nothing that acts.** It sends `ENV_BREACH`, and her reflexes (`core/soma/reflex_core.py`) know only
  `THERMAL_CRITICAL`, `SECURITY_BREACH`, `DISK_FULL` and `IDENTITY_COLLAPSE`. They log an unknown signal, and do nothing.

## What does look at what is in her files

Her integrity guardian (`core/security/integrity_guardian.py`) is another thing, and it was watching. At 20:51 that
evening her running process said, at `/api/security/status`, that its signed list held 4,900 files, that it had last
looked 1,777 seconds before, and that nothing was changed or missing. It looks every 30 minutes. What it finds goes to
her emergency protocol, which acts on how threatened she is. Two limits: a change can stand for up to 30 minutes before it is
seen, and when its list is of another revision it makes the list again from what is there, so whatever is there then is
taken as right. Neither asks a model anything.

## Her reflexes

Her code sends four signals: `ENV_BREACH`, `STALL_DETECTED`, `NEURAL_FLOOD` and `NEURAL_OOC`. None is one of the four they
know, and no code was found that sends any of those. So nothing that was found can set one off. Each of the four only
logs a line. One of them is "Cutting off external socket connections due to breach signal.", and it cuts off nothing.

They are the only functions found that are named for something they do and only log. The search was for particular
words in a function's name, so others may be missed.

## Control, in what is reached (117)

| Where | Function | What is done with the answer | Where asking fails |
|---|---|---|---|
| `core/adaptation/abstraction_engine.py:97` | `AbstractionEngine.abstract_from_success` | chooses | raised |
| `core/adaptation/distillation_pipe.py:153` | `DistillationPipe._get_teacher_response` | chooses | said |
| `core/adaptation/epistemic_humility.py:202` | `EpistemicHumility._synthesize_heuristic` | chooses | said |
| `core/adaptation/heuristic_synthesizer.py:143` | `HeuristicSynthesizer.synthesize_from_telemetry` | chooses, fills | said |
| `core/adaptation/star_reasoner.py:877` | `STaRReasoner._rationalize_one` | chooses | raised |
| `core/affect/damasio_appraisal.py:202` | `_AppraisesWhatHappened._appraise_with_llm` | fills | raised |
| `core/agency/autonomous_task_engine.py:2563` | `AutonomousTaskEngine._get_alternative_approach` | chooses, fills | said |
| `core/agency/autonomous_task_engine.py:2698` | `AutonomousTaskEngine._synthesize_result` | chooses | silent |
| `core/audits/alignment_auditor.py:71` | `AlignmentAuditor.check_alignment` | chooses, fills | said |
| `core/audits/alignment_auditor.py:140` | `AlignmentAuditor.audit_response_tone` | chooses, fills | said |
| `core/autonomy/research_cycle.py:1051` | `ResearchCycle._extract_findings` | chooses, fills | said |
| `core/autonomy/research_cycle.py:1175` | `ResearchCycle._update_narrative` | chooses | said |
| `core/brain/abstract_thought_layer.py:214` | `AbstractThoughtLayer.ponder` | chooses | said |
| `core/brain/cognitive_engine_quick_reply.py:113` | `_AnswersTheDesktopDirectly._direct_user_facing_recovery` | chooses | said |
| `core/brain/deep_deliberation.py:157` | `DeepDeliberationEngine.deliberate` | chooses | said |
| `core/brain/deep_deliberation.py:271` | `DeepDeliberationEngine.deliberate` | chooses | said |
| `core/brain/discourse_tracker.py:135` | `DiscourseTracker._deep_update` | chooses | said |
| `core/brain/discourse_tracker.py:143` | `DiscourseTracker._deep_update` | chooses | said |
| `core/brain/initiative_engine.py:313` | `ProactiveInitiativeEngine._trigger_autonomous_conversation` | chooses | said |
| `core/brain/morphic_forking.py:75` | `MorphicForkingEngine._critic_gate` | chooses | said |
| `core/brain/predictive_engine.py:102` | `PredictiveEngine.evaluate` | chooses, scores | silent |
| `core/brain/react_loop.py:962` | `ReActLoop._run_generator` | chooses | said |
| `core/brain/react_loop.py:991` | `ReActLoop._run_generator` | chooses | said |
| `core/brain/react_loop.py:1117` | `ReActLoop._run_generator` | chooses | silent |
| `core/cognition/a_plan_to_an_end.py:287` | `_a_plan` | fills | silent |
| `core/cognition/asking_her_sources.py:251` | `read_a_choice` | chooses | silent |
| `core/cognition/cognitive_integration_layer.py:165` | `_run_inline_inference` | fills | said |
| `core/cognition/her_ways_of_thinking.py:204` | `_put_to` | chooses | raised |
| `core/cognition/how_she_goes_about_it.py:115` | `think_over` | chooses | raised |
| `core/cognition/indirect_meaning_proposals.py:181` | `consult_indirect_meaning` | fills | raised |
| `core/cognition/invoking_herself.py:210` | `_a_skill.use` | chooses | raised |
| `core/cognition/invoking_herself.py:429` | `_register.her_model` | chooses | raised |
| `core/cognition/reading_the_code.py:118` | `what_the_code_says` | chooses, fills | silent |
| `core/cognition/reading_the_rules.py:832` | `_read` | chooses, fills, scores | silent |
| `core/cognition/what_i_know_of_a_place.py:69` | `what_i_know_of` | fills | silent |
| `core/cognition/what_this_place_is.py:609` | `_a_reading` | chooses | silent |
| `core/cognitive/parallel_thought.py:35` | `ParallelThoughtStream.branch` | chooses | said |
| `core/cognitive/state_machine.py:625` | `StateMachine._handle_chat.stream_and_ui` | chooses | raised |
| `core/cognitive/state_machine.py:746` | `StateMachine._handle_chat` | chooses | said |
| `core/collective/delegator.py:994` | `AgentDelegator._run_agent` | chooses | said |
| `core/consciousness/metacognition.py:266` | `OmniReflector.reflect_on_experience` | chooses | raised |
| `core/consciousness/metacognition.py:283` | `OmniReflector.reflect_on_experience` | chooses | raised |
| `core/consciousness/phenomenological_experiencer.py:1184` | `PhenomenalSelfModel.run_witness_reflection` | chooses | silent |
| `core/consciousness/stream_of_being.py:1451` | `StreamOfBeing._run_deep_narrative` | chooses | silent |
| `core/consciousness/theory_of_mind.py:805` | `TheoryOfMindEngine._deep_analyze` | chooses | said |
| `core/context/chat_compression.py:397` | `ChatCompressionService._verified_summary` | chooses | said |
| `core/context/chat_compression.py:530` | `ChatCompressionService.compress` | chooses | said |
| `core/conversation_reflection.py:574` | `ConversationReflector._extract_preferences` | chooses | raised |
| `core/conversation_reflection.py:687` | `ConversationReflector._extract_shared_ground` | chooses, fills | raised |
| `core/epistemics/opinion_engine.py:130` | `OpinionEngine.form_opinion` | chooses | said |
| `core/ethics/adversarial_conscience.py:184` | `AdversarialConscienceEngine.challenge` | chooses | said |
| `core/evolution/singularity_loops.py:350` | `SingularityLoops._loop_goal_advancement` | chooses | silent |
| `core/fictional/mist.py:213` | `TemporalDilationScheduler._idle_cycle` | chooses, scores | said |
| `core/goals/directive_conflict_sentinel.py:134` | `DirectiveConflictSentinel.scan_semantic` | chooses | said |
| `core/goals/goal_drift_detector.py:43` | `GoalDriftDetector.check_drift` | chooses | said |
| `core/governance/need_to_know.py:163` | `NeedToKnowPolicy.minimize_deep` | chooses | said |
| `core/guardians/threat_watch.py:153` | `ThreatWatch.deep_scan` | chooses | said |
| `core/introspection/inner_monologue.py:569` | `InnerMonologue._deepen_with_api` | chooses, fills | said |
| `core/kernel/upgrades_10x.py:1097` | `GodModeToolPhase._llm_select_skill` | chooses | said |
| `core/learning/continuous_learning.py:241` | `ContinuousLearningEngine._extract_knowledge_async` | chooses, fills | said |
| `core/learning/continuous_learning.py:338` | `ContinuousLearningEngine.consolidate_experiences` | chooses, fills | said |
| `core/learning/selfplay_flywheel.py:187` | `SelfPlayFlywheel._burst` | chooses, scores | raised |
| `core/memory/sovereign_pruner.py:177` | `SovereignPruner._consolidate` | chooses | silent |
| `core/memory/sovereign_pruner.py:191` | `SovereignPruner._consolidate` | chooses | silent |
| `core/morality/aggregate_harm.py:90` | `AggregateHarmEvaluator.deep_estimate` | scores | said |
| `core/morality/honesty_governor.py:84` | `HonestyGovernor.vet_output_deep` | chooses | said |
| `core/motivation/aesthetic_critic.py:48` | `AestheticCritic.critique_code` | fills | said |
| `core/motivation/aesthetic_critic.py:86` | `AestheticCritic.critique_thought` | fills | said |
| `core/motivation/goal_hierarchy.py:178` | `GoalHierarchy.propose_subgoals` | chooses | said |
| `core/motivation/goal_hierarchy.py:347` | `GoalHierarchy.detect_conflicts` | chooses | said |
| `core/orchestrator/mixins/autonomy.py:389` | `AutonomyMixin._run_autonomous_brain_reflection` | chooses | said |
| `core/orchestrator/mixins/learning_evolution.py:141` | `LearningEvolutionMixin._learn_from_exchange` | chooses, fills, scores | said |
| `core/orchestrator/mixins/learning_evolution.py:331` | `LearningEvolutionMixin._peer_generate_and_persist_goal` | chooses | said |
| `core/orchestrator/mixins/message_handling.py:1184` | `MessageHandlingMixin._process_user_input_core` | chooses | raised |
| `core/orchestrator/mixins/response_processing.py:877` | `ResponseProcessingMixin._attempt_fast_path` | chooses, scores | raised |
| `core/phases/cognitive_routing_unitary.py:879` | `CognitiveRoutingPhase._execute_llm` | chooses | raised |
| `core/phases/kept_procedures_in_a_turn.py:104` | `the_kind_she_reads_it_as` | chooses | silent |
| `core/phases/kept_procedures_in_a_turn.py:154` | `kept_answer_by_meaning` | chooses | said |
| `core/phases/response_generation.py:1943` | `ResponseGenerationPhase.execute` | chooses, scores | said |
| `core/phases/response_generation_unitary.py:5341` | `UnitaryResponsePhase.execute` | chooses, fills, scores | said |
| `core/phases/response_generation_unitary.py:5710` | `UnitaryResponsePhase.execute` | chooses | said |
| `core/phases/response_generation_unitary.py:5786` | `UnitaryResponsePhase.execute` | chooses | said |
| `core/phases/response_generation_unitary_proof_turns.py:62` | `_retry_against_the_answer_options` | chooses | said |
| `core/phases/response_generation_unitary_proof_turns.py:183` | `_repair_an_incomplete_proof_evaluation` | chooses | said |
| `core/planning/planner.py:588` | `Planner.decompose` | chooses | said |
| `core/planning/planner.py:722` | `Planner.revise_plan` | chooses | said |
| `core/planning/strategic_planner.py:39` | `StrategicPlanner.analyze_and_plan` | chooses | raised |
| `core/planning/strategic_planner.py:147` | `StrategicPlanner.replan_project` | chooses | raised |
| `core/predictive/trajectory_predictor.py:51` | `TrajectoryPredictor.predict_path` | fills, scores | said |
| `core/security/ice_sentinel.py:143` | `IntrusionSentinel.deep_inspect_input` | chooses | said |
| `core/self_modification/edits_her_model_proposes.py:127` | `edits_her_model_proposes` | fills | silent |
| `core/self_modification/evaluation_harness.py:104` | `EvaluationHarness.create_weakness_probe` | chooses | said |
| `core/self_modification/kernel_refiner.py:158` | `KernelRefiner._perform_deep_brain_audit` | chooses, fills | said |
| `core/self_modification/where_a_fault_lies.py:398` | `what_to_look_up` | fills | silent |
| `core/self_modification/where_a_fault_lies.py:424` | `judge` | chooses, fills | silent |
| `core/simulation/mental_simulator.py:90` | `MentalSimulator.simulate_action` | chooses, fills | said |
| `core/skill_management/hephaestus.py:355` | `HephaestusEngine.synthesize_logic_patch._patch_wrapped` | chooses, fills | said |
| `core/skills/coding_skill.py:57` | `CodingSkill.execute` | chooses | said |
| `core/skills/deep_research.py:139` | `generate_queries` | fills | raised |
| `core/skills/deep_research.py:232` | `reflection` | fills | raised |
| `core/skills/her_replies_to_mail.py:155` | `her_reply_to` | chooses | raised |
| `core/skills/screen_pursuit_a_way_on.py:255` | `_her_understanding` | chooses | silent |
| `core/skills/screen_pursuit_board_of_pieces.py:361` | `what_the_window_says_of_the_end` | chooses | silent |
| `core/skills/self_repair.py:106` | `SelfRepairSkill.execute` | chooses | said |
| `core/skills/train_self.py:165` | `TrainSelfSkill._trigger_finetuning` | chooses, fills | said |
| `core/skills/vision_actor.py:107` | `VisionActorSkill._locate_target` | chooses, fills | said |
| `core/skills/watching_along.py:635` | `her_turn` | chooses | raised |
| `core/sleep/dreamer_v2.py:357` | `DreamerV2.dream` | chooses | said |
| `core/synthesis.py:1183` | `ConversationalSynthesizer.synthesize_response` | chooses | said |
| `core/tools/tool_forge.py:87` | `ToolForge.forge_tool` | chooses | said |
| `core/utils/json_utils.py:215` | `SelfHealingJSON._llm_repair` | chooses, fills | raised |
| `core/world_model/belief_graph.py:774` | `BeliefGraph.calculate_surprise` | scores | said |
| `interface/routes/chat_capability_inventory.py:1079` | `_WebInterlocutorCognitiveComposer.generate` | chooses | said |
| `interface/routes/chat_capability_inventory.py:1112` | `_WebInterlocutorCognitiveComposer.generate` | chooses | silent |
| `interface/routes/chat_capability_inventory.py:1124` | `_WebInterlocutorCognitiveComposer.generate` | chooses | said |
| `interface/routes/chat_foreground_lane.py:478` | `_answer_from_fallback_ladder` | chooses | silent |
| `interface/routes/chat_reply_shaping.py:1263` | `_grounded_competent_recovery` | chooses | said |

## Consult-only as far as this can see, in what is reached (146)

| Where | Function | What is done with the answer | Where asking fails |
|---|---|---|---|
| `core/actuators/actuator_synthesis.py:225` | `ActuatorSynthesizer.synthesize_actuator_code` | words | raised |
| `core/adaptation/distillation_pipe.py:214` | `DistillationPipe._get_teacher_response` | words | said |
| `core/adaptation/dream_journal.py:157` | `DreamJournal.synthesize_dream` | words | said |
| `core/agency/agency_shard_work.py:117` | `_RunsOneShard._shard_wrapper` | words | said |
| `core/agency/autonomous_task_engine.py:1370` | `AutonomousTaskEngine._decompose_goal` | words | silent |
| `core/agency/autonomous_task_engine.py:2478` | `AutonomousTaskEngine._verify_step` | words | said |
| `core/agency/autonomous_task_engine.py:2822` | `AutonomousTaskEngine._register_default_tools._think` | words | raised |
| `core/agency/cognitive_loop_pathway.py:126` | `_RouterDeliberator.deliberate` | words | said |
| `core/agency/goal_planner.py:192` | `GoalPlanner._default_generate` | words | said |
| `core/agency/her_reasoning.py:208` | `generator.generate` | words | raised |
| `core/agency/latent_distiller.py:46` | `LatentSpaceDistiller.distill_session` | words | said |
| `core/agency/naming_what_she_sees.py:580` | `_wonder_at.asked` | words | silent |
| `core/agency/self_play.py:71` | `ContinuousSelfPlay._ask_her_model` | words | raised |
| `core/agi/curiosity_explorer.py:759` | `CuriosityExplorer._llm_synthesis_outcome` | words | silent |
| `core/agi/hierarchical_planner.py:540` | `HierarchicalPlanner.decompose_goal` | words | said |
| `core/autonomy/autonomous_initiative_loop.py:667` | `AutonomousInitiativeLoop._curriculum_practice_step._solve` | words | raised |
| `core/autonomy/genuine_refusal.py:576` | `RefusalEngine._generate` | words | said |
| `core/autonomy/proactive_presence.py:707` | `ProactivePresence._world_feed_reaction` | words | said |
| `core/autonomy/proactive_presence.py:744` | `ProactivePresence._goal_update` | words | said |
| `core/autonomy/proactive_presence.py:796` | `ProactivePresence._open_reflection` | words | said |
| `core/autonomy/proactive_presence.py:850` | `ProactivePresence._topic_emission` | words | said |
| `core/autonomy/proactive_presence.py:887` | `ProactivePresence._checkin_message` | words | said |
| `core/autonomy/research_cycle.py:960` | `ResearchCycle._direct_llm_research` | words | said |
| `core/brain/cognitive_engine.py:3918` | `CognitiveEngine.generate._raw_generate` | words | raised |
| `core/brain/cognitive_engine.py:3977` | `CognitiveEngine.generate` | words | raised |
| `core/brain/cognitive_engine_quick_reply.py:608` | `_AnswersTheDesktopDirectly._direct_desktop_quick_reply_part_6` | words | raised |
| `core/brain/cognitive_engine_quick_reply.py:885` | `_AnswersTheDesktopDirectly._direct_desktop_quick_reply_amplify._gen` | words | raised |
| `core/brain/cognitive_engine_thinking_loop.py:1348` | `_RunsTheThinkingLoop._run_thinking_loop` | words | said |
| `core/brain/cognitive_manager.py:61` | `CognitiveManager.generate_autonomous_thought` | words | raised |
| `core/brain/compression.py:37` | `ContextCompressor.compress` | words | raised |
| `core/brain/deliberation.py:83` | `DeliberationController.deliberate` | words | said |
| `core/brain/influence_turn_probe.py:132` | `run_probe_turn` | words | raised |
| `core/brain/language_center.py:423` | `LanguageCenter._dispatch` | words | said |
| `core/brain/language_center.py:459` | `LanguageCenter._dispatch_with_messages` | words | said |
| `core/brain/language_center.py:486` | `LanguageCenter._dispatch_stream` | words | said |
| `core/brain/metacognitive_monitor.py:112` | `MetacognitiveMonitor.evaluate` | words | silent |
| `core/brain/metacognitive_monitor.py:192` | `MetacognitiveMonitor._revise` | words | said |
| `core/brain/narrative_memory.py:127` | `_composed` | words | raised |
| `core/brain/narrator.py:95` | `NarratorService.narrate_action` | words | said |
| `core/brain/predictive_engine.py:60` | `PredictiveEngine.predict` | words | said |
| `core/brain/reasoning_background.py:170` | `_check_one_she_answered.generate` | words | raised |
| `core/brain/reasoning_background.py:201` | `_learn_one_step.propose_one` | words | raised |
| `core/brain/reasoning_precompute.py:154` | `PrecomputeQueue._default_solve_fn._solve._gen` | words | raised |
| `core/brain/resting_rhythm.py:119` | `RestingRhythm.maybe_rest` | words | raised |
| `core/brain/scratchpad.py:283` | `ScratchpadEngine._call` | words | raised |
| `core/capabilities/self_code_improver.py:892` | `_generate` | words | silent |
| `core/cognition/asking_her_sources.py:149` | `_her_model` | words | raised |
| `core/cognition/cognitive_integration_layer.py:678` | `CognitiveIntegrationLayer._process_turn_inner` | words | said |
| `core/cognition/cognitive_integration_layer.py:818` | `CognitiveIntegrationLayer.process_autonomous` | words | said |
| `core/cognition/knowledge_enrichment.py:311` | `KnowledgeEnricher._extract` | words | said |
| `core/cognitive/state_machine.py:763` | `StateMachine._handle_chat._retry_dialogue` | words | raised |
| `core/cognitive/state_machine.py:1491` | `StateMachine._execute_skill_logic` | words | said |
| `core/collective/delegator.py:674` | `AgentDelegator.synthesize_consensus` | words | said |
| `core/collective/strategic_synthesis.py:115` | `StrategicSynthesizer.synthesize_strategic_plan` | words | said |
| `core/consciousness/counterfactual_engine.py:420` | `CounterfactualEngine._llm_simulate` | words | said |
| `core/consciousness/experience_consolidator.py:516` | `ExperienceConsolidator._run_consolidation_inference._do_inference` | words | raised |
| `core/consciousness/metacognition.py:143` | `MetaCognitiveMonitor._evaluate_with_llm` | words | said |
| `core/consciousness/metacognition.py:418` | `MetaCognitionEngine.perform_architectural_audit` | words | said |
| `core/consciousness/neologism_engine.py:413` | `NeologismEngine._generate_neologism` | words | said |
| `core/consciousness/phenomenological_experiencer.py:1058` | `PhenomenalSelfModel.run_deep_narrative_update` | words | silent |
| `core/consciousness/theory_of_mind.py:851` | `TheoryOfMindEngine.predict_reaction` | words | raised |
| `core/construction/build_app_system.py:89` | `_ask_the_model` | words | raised |
| `core/conversation/conversational_momentum_engine.py:164` | `ConversationalMomentumEngine.generate_spontaneous_turn` | words | raised |
| `core/conversation/hierarchical_memory_orchestrator.py:265` | `HierarchicalMemoryOrchestrator._perform_hierarchical_compaction` | words | said |
| `core/conversation/memory.py:92` | `EnhancedMemorySystem.learn_fact_from_interaction` | words | said |
| `core/conversation_reflection.py:390` | `ConversationReflector._generate_reflection` | words | said |
| `core/conversation_reflection.py:405` | `ConversationReflector._generate_reflection` | words | said |
| `core/coordinators/metabolic_coordinator.py:1543` | `MetabolicCoordinator.consolidate_long_term_memory` | words | said |
| `core/epistemics/opinion_engine.py:277` | `OpinionEngine.surface_random` | words | said |
| `core/evolution/persona_evolver.py:226` | `PersonaEvolver.run_evolution_cycle` | words | said |
| `core/fictional/jarvis.py:376` | `ProactiveAnticipationEngine._fire_initiation` | words | said |
| `core/kernel/upgrades_10x.py:251` | `EternalMemoryPhase._generate_eternal_summary` | words | said |
| `core/kernel/upgrades_10x.py:372` | `TrueEvolutionPhase.execute._background_explore` | words | said |
| `core/kernel/upgrades_10x.py:1150` | `GodModeToolPhase._extract_params` | fills | said |
| `core/kernel/upgrades_10x.py:1659` | `EternalGrowthEngine._compute_growth_proposal` | words | raised |
| `core/knowledge/bottling.py:102` | `KnowledgeBottlingEngine.bottle` | words | said |
| `core/knowledge/compiled_understanding.py:386` | `ConceptCompiler._model_digest` | words | silent |
| `core/learning/continuous_learning.py:399` | `ContinuousLearningEngine.metabolic_compression` | words | said |
| `core/memory/attention.py:96` | `AttentionSummarizer._generate_seed_thought` | words | said |
| `core/memory/context_pruner.py:53` | `ContextPruner.prune_history` | words | said |
| `core/memory/vector_memory_engine.py:1380` | `ConsolidationEngine._merge_memories` | words | said |
| `core/orchestrator/coordinators/memory.py:273` | `MemoryCoordinator.consolidate_working_memory` | words | said |
| `core/orchestrator/main.py:332` | `_start_the_perception_organs._generate_orientation` | words | said |
| `core/orchestrator/mixins/context_streaming.py:382` | `ContextStreamingMixin.chat_stream` | words | said |
| `core/orchestrator/mixins/context_streaming.py:650` | `ContextStreamingMixin._consolidate_long_term_memory` | words | said |
| `core/orchestrator/mixins/message_handling.py:884` | `MessageHandlingMixin._process_user_input_core_response` | words | raised |
| `core/orchestrator/mixins/message_handling.py:912` | `MessageHandlingMixin._process_user_input_core_response` | words | said |
| `core/orchestrator/mixins/message_pipeline.py:245` | `MessagePipelineMixin._generate_fallback` | words | said |
| `core/orchestrator/mixins/response_processing.py:454` | `ResponseProcessingMixin._finalize_response._execute_followup` | words | said |
| `core/orchestrator/mixins/response_processing.py:543` | `ResponseProcessingMixin._handle_thinking_timeout` | words | said |
| `core/perception/ambient_utterance.py:36` | `compose_at_the_desk` | words | raised |
| `core/perception/sensory_integration.py:644` | `VisionSystem.analyze` | words | said |
| `core/phases/response_generation.py:1151` | `ResponseGenerationPhase._maybe_amplify_response._gen` | words | said |
| `core/phases/response_generation.py:2186` | `ResponseGenerationPhase.execute._raw_generate` | words | raised |
| `core/phases/response_generation.py:2460` | `ResponseGenerationPhase.execute._retry_dialogue` | words | raised |
| `core/phases/response_generation_amplifiers.py:119` | `_AmplifiesTheDraft._maybe_amplify_response._make_gen._gen` | words | said |
| `core/phases/response_generation_amplifiers.py:285` | `_AmplifiesTheDraft._maybe_amplify_conversation._gen` | words | said |
| `core/phases/response_generation_unitary.py:5515` | `UnitaryResponsePhase.execute._repair_symbolically_rejected_answer` | words | said |
| `core/phases/response_generation_unitary.py:5909` | `UnitaryResponsePhase.execute._raw_generate` | words | raised |
| `core/phases/response_generation_unitary.py:6040` | `UnitaryResponsePhase.execute._retry_dialogue` | words | silent |
| `core/planning/mission_state.py:928` | `MissionState._summarize_sources` | words | said |
| `core/planning/task_decomposer.py:315` | `TaskDecomposer._llm_decompose` | words | said |
| `core/reasoning/critic_engine.py:170` | `CriticEngine.critique_plan` | words | said |
| `core/reasoning/critic_engine.py:173` | `CriticEngine.critique_plan` | words | said |
| `core/reasoning/game_answer.py:34` | `_ask_the_model` | words | raised |
| `core/reasoning/native_system2.py:1566` | `NativeSystem2Engine._default_action_generator` | words | said |
| `core/resilience/reflex_engine.py:141` | `ReflexEngine.get_emergency_response` | words | raised |
| `core/search/research_pipeline.py:1909` | `ResearchSearchPipeline._reason` | words | silent |
| `core/search/research_pipeline.py:1920` | `ResearchSearchPipeline._reason` | words | silent |
| `core/search/research_pipeline.py:1933` | `ResearchSearchPipeline._reason` | words | silent |
| `core/self_modification/code_repair.py:354` | `CodeFixGenerator._generate_fix_code` | words | said |
| `core/self_modification/error_intelligence.py:603` | `AutomatedDiagnosisEngine.diagnose_pattern` | words | said |
| `core/self_modification/growth_ladder.py:334` | `GrowthLadder._request_self_consent` | words | said |
| `core/senses/continuous_vision.py:793` | `ContinuousSensoryBuffer.query_visual_context` | words | said |
| `core/senses/screen_vision.py:142` | `LocalVision.analyze_moment._vision_payload` | words | raised |
| `core/sim/outcome_simulator.py:206` | `OutcomeSimulationEngine.simulate` | words | said |
| `core/sim/scenario_forge.py:151` | `ScenarioForge.forge` | words | said |
| `core/skill_management/hephaestus.py:472` | `HephaestusEngine._draft_logic` | words | said |
| `core/skills/deep_research.py:287` | `synthesize_answer._attempt` | words | raised |
| `core/skills/deep_research.py:293` | `synthesize_answer._attempt` | words | silent |
| `core/skills/deep_research.py:301` | `synthesize_answer._attempt` | words | raised |
| `core/skills/grounded_search.py:24` | `_LocalOnlyRouter.think` | words | raised |
| `core/skills/her_reply_in_a_conversation.py:56` | `her_reply` | words | raised |
| `core/skills/self_evolution.py:130` | `SelfEvolutionSkill._think_with_timeout` | words | raised |
| `core/skills/self_improvement.py:179` | `SelfImprovementSkill._process_new_knowledge` | words | said |
| `core/skills/self_improvement.py:230` | `SelfImprovementSkill._perform_system_check` | words | said |
| `core/skills/sleep.py:209` | `SleepSkill.execute` | words | said |
| `core/skills/test_generator.py:203` | `TestGeneratorSkill.execute` | words | said |
| `core/skills/web_search.py:42` | `_DeepResearchBrainAdapter.generate` | words | raised |
| `core/somatic/sensory_motor_cortex.py:542` | `SensoryMotorCortex._parse_semantic_meaning` | words | said |
| `core/together/remarks.py:123` | `_her_remark` | words | said |
| `core/world_model/belief_graph.py:763` | `BeliefGraph.predict_outcome` | words | said |
| `core/world_model/expectation_engine.py:136` | `ExpectationEngine._run_internal_analysis` | words | raised |
| `core/world_model/expectation_engine.py:151` | `ExpectationEngine._run_internal_analysis` | words | raised |
| `interface/routes/chat.py:3903` | `_run_cognitive_engine_chat_turn._attempt_repair_retry.repair_engine_think_operation` | words | raised |
| `interface/routes/chat.py:4355` | `_run_cognitive_engine_chat_turn.engine_think_operation` | words | raised |
| `interface/routes/chat_carrying_out.py:418` | `_her_words` | words | said |
| `interface/routes/chat_foreground_lane.py:1067` | `_protected_foreground_reply` | words | said |
| `interface/routes/chat_own_source.py:639` | `_attempt_generated_social_grounding_repair` | words | said |
| `interface/routes/chat_reply_repair.py:192` | `_stabilize_user_facing_reply_part_3` | words | raised |
| `interface/routes/her_own_time.py:106` | `_thinks` | words | silent |
| `interface/routes/her_own_time.py:110` | `_thinks` | words | silent |
| `interface/routes/her_own_time.py:214` | `_tell` | words | raised |
| `skills/hobbies.py:641` | `HobbyEngine._do_generate` | words | silent |
| `skills/hobbies.py:648` | `HobbyEngine._do_generate` | words | silent |
| `skills/social_media.py:714` | `SocialVoice._llm` | words | silent |

## Not reached by imports (36)

| Where | Function | What is done with the answer | Where asking fails |
|---|---|---|---|
| `core/audits/tool_auditor.py:85` | `ToolAuditor.audit_tool_selection` | words | said |
| `core/autonomy/personhood_engine.py:188` | `PersonhoodEngine._generate_thought` | words | said |
| `core/brain/cognitive_patch.py:67` | `CognitivePatchStrategy.apply` | chooses, fills | said |
| `core/brain/context_limit.py:67` | `compact_working_memory` | words | said |
| `core/brain/cross_tier_verifier.py:200` | `CrossTierVerifier._generate` | words | raised |
| `core/brain/planner.py:36` | `Planner.score_plan` | scores | raised |
| `core/brain/semantic_memory.py:494` | `SemanticMemory.consolidate_from_history` | chooses | said |
| `core/cognition/semantic_source_consultation.py:123` | `consult_semantic_sources` | chooses, fills | raised |
| `core/consciousness/constitutive_expression.py:427` | `ConstitutiveExpressionLayer._constitute` | words | said |
| `core/context/tool_distillation.py:216` | `ToolOutputDistillationService.distill` | words | said |
| `core/conversation/conversation_loop.py:248` | `AutonomousConversationLoop.process_user_input` | words | said |
| `core/conversation/conversation_loop.py:598` | `AutonomousConversationLoop._generate_conversational_response` | chooses | said |
| `core/conversation/conversation_loop.py:697` | `AutonomousConversationLoop._synthesize_response` | words | said |
| `core/coordinators/cognitive_coordinator.py:316` | `CognitiveCoordinator.attempt_fast_path` | words | raised |
| `core/coordinators/cognitive_coordinator.py:600` | `CognitiveCoordinator.generate_fallback` | words | said |
| `core/coordinators/cognitive_coordinator.py:771` | `CognitiveCoordinator.perform_autonomous_thought` | chooses | said |
| `core/coordinators/cognitive_coordinator.py:906` | `CognitiveCoordinator.generate_autonomous_thought` | words | said |
| `core/coordinators/knowledge_extractor.py:143` | `KnowledgeExtractor._extract_via_llm` | chooses, fills, scores | said |
| `core/coordinators/message_coordinator.py:501` | `MessageCoordinator.chat_stream` | words | said |
| `core/council/debate.py:48` | `ParliamentDebate.conduct` | chooses, scores | said |
| `core/council/debate.py:62` | `ParliamentDebate.conduct` | chooses, scores | said |
| `core/council/debate.py:73` | `ParliamentDebate.conduct` | chooses, scores | said |
| `core/council/debate.py:87` | `ParliamentDebate.conduct` | chooses, scores | said |
| `core/council/debate.py:142` | `ParliamentDebate.conduct` | chooses, fills, scores | said |
| `core/factory/code_writer.py:61` | `CodeWriter.write_patch` | chooses | said |
| `core/intent/intent_gate.py:453` | `IntentClassifierQueue._classify_via_llm` | chooses, fills, scores | said |
| `core/neuroweb/cns.py:87` | `CentralNervousSystem.process_stimulus` | fills | said |
| `core/science/scientist.py:56` | `Scientist.run_scientific_cycle` | chooses | said |
| `core/senses/continuous_perception.py:264` | `ContinuousPerceptionEngine._continuous_ambient_loop` | chooses | said |
| `core/sleep/dream_processor.py:51` | `DreamProcessor.dream` | scores | said |
| `core/sleep/dream_processor.py:221` | `DreamProcessor._contract_graph` | chooses | said |
| `core/social/conversational_profile.py:711` | `ConversationalProfiler._deep_llm_analysis` | chooses | said |
| `core/subject/language_organ.py:184` | `bring_up_language` | words | silent |
| `core/swarm/worker_pool.py:88` | `SandboxedWorker.execute_task` | words | said |
| `core/voice/voice_bridge.py:93` | `VoiceConversationBridge._run_cognitive_engine` | words | said |
| `llm/client.py:54` | `OpenAIClient.call` | chooses | said |
