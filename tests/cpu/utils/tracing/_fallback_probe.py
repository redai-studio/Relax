# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Check the public tracing adapters with RL Lens unavailable in this
process."""

import asyncio
import importlib.abc
import os
import sys


class MissingLens(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "rl_lens":
            raise ModuleNotFoundError("No module named 'rl_lens'", name=fullname)


def main() -> None:
    sys.meta_path.insert(0, MissingLens())
    os.environ.update(
        RL_LENS_ENABLED="true",
        RL_LENS_RUN_ID="existing",
        OTEL_SERVICE_NAME="native",
        NEMO_LENS_ENABLED="1",
        MEGATRON_OTEL_ENABLED="1",
        LOG_LEVEL="INFO",
    )
    before = dict(os.environ)
    import relax.utils.tracing as tracing
    from relax.utils.tracing import advantage, agentic, decorators, rollout, service, train

    assert not tracing.enabled()
    tracing.initialize_run(object())
    tracing.record_job_setup(object())
    tracing.set_process_role("actor", group="actor")
    tracing.flush()
    assert os.environ == before
    assert tracing.current_headers() == {}
    assert tracing.process_attributes() == {}
    assert tracing.get_runtime_envs() == {
        key: value for key, value in before.items() if key.startswith(("OTEL_", "NEMO_LENS_"))
    }
    empty_headers = {}
    headers = {"traceparent": "incoming", "X-Routing-Key": "session"}
    assert tracing.inject_context(empty_headers) is empty_headers
    assert tracing.inject_context(headers) is headers
    assert tracing.inject_context() is None
    assert tracing.inject_context(headers, parent=object(), provided=headers) is headers

    def original(*args, **kwargs):
        return args, kwargs

    async def asynchronous(value):
        return value

    for decorate in [
        tracing.traced("custom"),
        tracing.trace_iteration,
        decorators.trace_reward(args_arg="args", sample_arg="samples"),
        decorators.trace_transfer(samples_arg="samples", partition_arg="partition"),
        decorators.trace_filter_function,
        rollout.trace_rollout_sample(args_arg="args", sample_arg="sample"),
        train.trace_log_probs(prefix_arg="prefix"),
        train.trace_train_rank,
        train.trace_model_train(step_arg="step", model_arg="model", get_args=lambda: None),
        service.trace_service_init,
    ]:
        assert decorate(original) is original
        assert decorate(asynchronous) is asynchronous
    assert asyncio.run(asynchronous(7)) == 7

    config = object()
    rollout.record_sample_mode("generate")
    tracing.set_process_attribute("rl.parallel.global.rank", 0)
    train.record_samples(object())
    train.record_optimizer_result(True)
    advantage.record_deferred_advantage_results(object(), object())
    for record in [
        advantage.record_cpu_advantage_results,
        advantage.record_custom_advantage_results,
    ]:
        record(object(), object(), object())

    for name in [
        "actor_step",
        "rollout_step",
        "rollout_generate",
        "rollout_sample",
        "agent_run",
        "reward_score",
        "data_filter",
        "data_transfer",
        "log_probs",
        "advantage_compute",
        "train_step",
        "train_rank",
        "train",
        "weight_sync",
        "actor_publish_weights",
    ]:
        with getattr(tracing.stages, name)(step=3) as span:
            span.set("key", "value")
            span.data("data", object())
            span.add_link(headers)
            assert span.span is None and span.headers() == {} and span.child_attributes() == {}
            assert span.context() is None and isinstance(span.freeze_end(), int)
            span.mark_error(RuntimeError("ignored"))
            span.end(RuntimeError("ignored"))

    for context in [tracing.stage("custom"), tracing.iteration_context(3), train.record_update(config, 0, 0, "actor")]:
        try:
            with context:
                raise ValueError("business error")
        except ValueError as error:
            assert str(error) == "business error"
        else:
            raise AssertionError("business exception was swallowed")

    session = agentic.SessionTrace(config, group=object(), spec=object())
    session.start()
    session.record_chat_trace_id(headers)
    session.record_config(input_payload={}, sampling_params={})
    session.record_step(3)
    session.record_execution_end(RuntimeError())
    session.record_states(object())
    session.record_exports(object(), 0)
    session.finish(False, error=RuntimeError(), observation=object())

    assert not any(name == "rl_lens" or name.startswith("rl_lens.") for name in sys.modules)
    assert "torch" not in sys.modules and "ray" not in sys.modules


if __name__ == "__main__":
    main()
