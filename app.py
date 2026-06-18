"""
Navis MVP - Autonomous Maritime Freight & Customs Agent

Run:
    python app.py

Required environment variable:
    OPENAI_API_KEY=your_openai_api_key

Optional environment variables:
    OPENAI_MODEL=gpt-4o
    OPENAI_TEMPERATURE=0.2
"""

from __future__ import annotations

import os
from textwrap import dedent
from typing import Any

from crewai import Agent, Crew, Process, Task
from crewai.llms.base_llm import BaseLLM
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI


DEFAULT_MANIFEST = dedent(
    """
    INTERNATIONAL CARGO MANIFEST - MV ATLANTIC ORION
    Voyage: NA-0426 | Origin: Shenzhen, China | Destination: Santos, Brazil
    Consignee: Aurora Industrial Parts LTDA
    Incoterm: CIF | Declared Currency: USD

    Cargo Lines:
    1. 420 cartons - "smart sensor modules for industrial cold chain"
       Declared HS Code: 8542.39
       Declared Value: 185,000
       Gross Weight: 5,600 kg
       Country of Origin: China
       Notes: includes lithium coin-cell batteries embedded in each unit.

    2. 80 pallets - "aluminum mounting frames for refrigerated containers"
       Declared HS Code: 7616.99
       Declared Value: 92,000
       Gross Weight: 18,400 kg
       Country of Origin: China

    3. 24 crates - "spare compressor assemblies"
       Declared HS Code: 8414.30
       Declared Value: 140,000
       Gross Weight: 9,800 kg
       Country of Origin: China

    Known Issues:
    - Commercial invoice mentions "IoT temperature tracker with wireless module",
      which may conflict with the declared HS code 8542.39.
    - Battery declaration appears incomplete for maritime dangerous goods screening.
    - Importer requested urgent delivery to avoid a factory shutdown.
    - Destination terminal free time: 5 days.
    - Estimated demurrage after free time: USD 1,250 per container per day.
    - Shipment volume: 4 x 40' reefer containers.
    """
).strip()


class CrewAILangChainOpenAIAdapter(BaseLLM):
    """CrewAI-compatible wrapper around LangChain's ChatOpenAI.

    CrewAI 1.x validates agent LLMs as either model strings or CrewAI BaseLLM
    instances. This adapter preserves the requested LangChain ChatOpenAI
    integration while exposing the BaseLLM interface expected by CrewAI.
    """

    chat_model: ChatOpenAI

    def call(
        self,
        messages: str | list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        callbacks: list[Any] | None = None,
        available_functions: dict[str, Any] | None = None,
        from_task: Task | None = None,
        from_agent: Agent | None = None,
        response_model: type[Any] | None = None,
    ) -> str | Any:
        if tools:
            raise NotImplementedError(
                "This Navis MVP adapter is configured for text-only agent tasks. "
                "Remove tools or extend the adapter with LangChain tool binding."
            )

        formatted_messages = self._format_messages(messages)
        langchain_messages = []

        for message in formatted_messages:
            role = message["role"]
            content = self._message_content_to_text(message.get("content", ""))

            if role == "system":
                langchain_messages.append(SystemMessage(content=content))
            elif role == "assistant":
                langchain_messages.append(AIMessage(content=content))
            else:
                langchain_messages.append(HumanMessage(content=content))

        response = self.chat_model.invoke(langchain_messages)
        content = self._apply_stop_words(str(response.content))

        usage = response.response_metadata.get("token_usage")
        if isinstance(usage, dict):
            self._track_token_usage_internal(usage)

        if response_model:
            return self._validate_structured_output(content, response_model)

        return content

    @staticmethod
    def _message_content_to_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, dict):
                    parts.append(str(block.get("text") or block.get("content") or block))
                else:
                    parts.append(str(block))
            return "\n".join(parts)
        return str(content)


def build_llm() -> CrewAILangChainOpenAIAdapter:
    """Create the OpenAI chat model used by every Navis agent."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Define it before running: "
            "set OPENAI_API_KEY=your_openai_api_key"
        )

    model = os.getenv("OPENAI_MODEL", "gpt-4o")
    temperature = float(os.getenv("OPENAI_TEMPERATURE", "0.2"))
    chat_model = ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=api_key,
    )

    return CrewAILangChainOpenAIAdapter(
        model=model,
        temperature=temperature,
        chat_model=chat_model,
    )


def build_agents(
    llm: CrewAILangChainOpenAIAdapter,
) -> tuple[Agent, Agent, Agent]:
    """Build the three domain agents that compose the Navis workflow."""
    customs_officer = Agent(
        role="Customs & Compliance Officer",
        goal=(
            "Analyze international cargo manifests, identify customs compliance "
            "risks, validate HS code consistency, and estimate fiscal exposure."
        ),
        backstory=(
            "You are a senior customs compliance specialist for maritime imports. "
            "You detect misclassification, missing declarations, sanctions or origin "
            "risks, and fiscal exposure before cargo reaches port."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    freight_strategist = Agent(
        role="Freight Broker Strategist",
        goal=(
            "Optimize maritime freight routing and port handling decisions based "
            "on compliance risk, urgency, demurrage exposure, and total landed cost."
        ),
        backstory=(
            "You are a freight broker strategist who balances routing speed, "
            "terminal risk, customs holds, transshipment reliability, and demurrage "
            "costs for time-sensitive ocean shipments."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    logistics_dispatcher = Agent(
        role="Logistics Dispatcher Executer",
        goal=(
            "Consolidate customs and freight strategy outputs into clean, "
            "structured operational payloads ready for ERP ingestion."
        ),
        backstory=(
            "You are an execution-focused logistics dispatcher. You transform "
            "complex agent analysis into concise markdown reports, decision logs, "
            "and structured payloads for transport and ERP teams."
        ),
        llm=llm,
        verbose=True,
        allow_delegation=False,
    )

    return customs_officer, freight_strategist, logistics_dispatcher


def build_tasks(
    manifest: str,
    customs_officer: Agent,
    freight_strategist: Agent,
    logistics_dispatcher: Agent,
) -> tuple[Task, Task, Task]:
    """Create sequential tasks, passing each agent's result into the next task."""
    customs_task = Task(
        description=dedent(
            f"""
            Analyze the following international cargo manifest for customs and
            compliance risks.

            Manifest:
            ---
            {manifest}
            ---

            Required analysis:
            - Identify suspicious or inconsistent HS codes.
            - Explain likely customs issues and missing documentation.
            - Estimate fiscal exposure using reasonable assumptions for duties,
              taxes, penalties, storage, or reclassification risk.
            - Assign a risk score from 0 to 100.
            - Recommend immediate corrective actions before arrival.
            """
        ).strip(),
        expected_output=(
            "A structured compliance risk memo with HS code findings, fiscal "
            "risk calculations, risk score, assumptions, and corrective actions."
        ),
        agent=customs_officer,
    )

    freight_task = Task(
        description=dedent(
            """
            Use the Customs & Compliance Officer output to define the best freight
            and port-handling strategy.

            Required analysis:
            - Recommend the best maritime logistics path for this urgent shipment.
            - Estimate demurrage exposure if customs holds last 2, 5, or 10 days.
            - Decide whether to expedite document correction, reroute, hold at
              origin/transshipment, or proceed to destination.
            - Explain how the strategy reduces bureaucracy-related costs.
            - Produce a concise operational recommendation for the dispatcher.
            """
        ).strip(),
        expected_output=(
            "A freight strategy memo with routing decision, demurrage scenarios, "
            "cost tradeoffs, and a recommended action plan."
        ),
        agent=freight_strategist,
        context=[customs_task],
    )

    dispatcher_task = Task(
        description=dedent(
            """
            Consolidate the prior analyses into a final executive Markdown report
            and ERP-ready payload.

            Required output format:
            # Navis Executive Dispatch Report
            ## Shipment Snapshot
            ## Customs Risk Summary
            ## Freight Strategy
            ## Financial Exposure
            ## Recommended Next Actions
            ## ERP Payload

            ERP Payload requirements:
            - Use a fenced JSON block.
            - Include shipment_id, vessel, origin, destination, risk_score,
              compliance_status, recommended_route_action, estimated_exposure_usd,
              demurrage_scenarios_usd, required_documents, and next_actions.
            - Keep the JSON clean enough to be copied into an ERP integration test.
            """
        ).strip(),
        expected_output=(
            "A clean Markdown executive report with a valid JSON ERP payload "
            "summarizing customs, freight, financial, and execution decisions."
        ),
        agent=logistics_dispatcher,
        context=[customs_task, freight_task],
    )

    return customs_task, freight_task, dispatcher_task


def run_navis(manifest: str = DEFAULT_MANIFEST) -> str:
    """Run the complete sequential Navis crew and return the final report."""
    llm = build_llm()
    agents = build_agents(llm)
    tasks = build_tasks(manifest, *agents)

    crew = Crew(
        agents=list(agents),
        tasks=list(tasks),
        process=Process.sequential,
        verbose=True,
    )

    result = crew.kickoff()
    return str(result)


def main() -> None:
    """Terminal entrypoint for the Navis MVP."""
    print("\nStarting Navis autonomous maritime workflow...\n")
    final_report = run_navis()
    print("\n" + "=" * 88)
    print("FINAL NAVIS OUTPUT")
    print("=" * 88 + "\n")
    print(final_report)


if __name__ == "__main__":
    main()
