import logging
import json

from cartesia.line import LlmAgent, LlmConfig

logger = logging.getLogger("agent")


async def get_agent(env, call_request):
    metadata = call_request.metadata or {}

    # dashboard system prompt if no resolved prompt was passed.
    resolved = metadata.get("system_prompt")

    if not resolved:
        template = call_request.agent.system_prompt or ""
        resolved = template

        for key, value in metadata.items():
            if isinstance(value, (dict, list)):
                value = json.dumps(value)

            resolved = resolved.replace(f"{{{{{key}}}}}", str(value))

    return LlmAgent(
        model="gpt-5-nano",
        config=LlmConfig(
            system_prompt=resolved or "You are a helpful assistant.",
            introduction=call_request.agent.introduction or "Hi!",
        ),
    )