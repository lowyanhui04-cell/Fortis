"""Integration tests for the IOC chatbot workflow."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from core import ioc_workflow
from core.routers import chat as chat_router
from server.orchestration import Orchestrator


@pytest.mark.parametrize(
    "message",
    [
        "/ioc",
        "Extract all IOCs from the uploaded incident report.",
        "List indicators of compromise.",
        "Identify security indicators.",
        "Please extract all IOCs.",
        "Show candidate indicators.",
        "Find IOCs in the uploaded document.",
        "Extract all IOCs from the engagement.",
    ],
)
def test_ioc_request_detection(message):
    assert ioc_workflow.is_ioc_request(message)


@pytest.mark.parametrize(
    "message",
    [
        "What is an IOC?",
        "Explain indicators of compromise.",
        "Review this firewall configuration.",
        "What are the risks in this IAM policy?",
        "Do not extract IOCs.",
        "Explain how to extract IOCs.",
        "Generate a report and list IOCs.",
        "List only malicious IOCs.",
        "Can you explain how to identify security indicators?",
        "Extract all IOCs and classify them as malicious.",
        "List IOCs from another engagement.",
    ],
)
def test_normal_chat_requests(message):
    assert not ioc_workflow.is_ioc_request(message)


def test_collect_engagement_indicators(monkeypatch):
    monkeypatch.setattr(
        ioc_workflow.vectorstore,
        "list_engagement_files",
        lambda engagement_id: ["incident.txt", "network.txt"],
    )

    documents = {
        "incident.txt": [
            "Suspicious IP: 203.0.113.45",
            "Repeated IP: 203.0.113.45",
        ],
        "network.txt": [
            "Connection to 203.0.113.45",
            "Connection to 198.51.100.27",
        ],
    }

    monkeypatch.setattr(
        ioc_workflow.vectorstore,
        "get_document_chunks",
        lambda engagement_id, filename: documents[filename],
    )

    result = ioc_workflow.collect_engagement_indicators(
        "engagement-a"
    )

    assert len(result["files"]) == 2
    assert len(result["indicators"]["ipv4"]) == 2

    assert result["indicators"]["ipv4"]["203.0.113.45"] == [
        "incident.txt",
        "network.txt",
    ]


def test_engagement_scope(monkeypatch):
    list_files = Mock(return_value=["incident.txt"])
    get_chunks = Mock(
        return_value=["Suspicious IP: 203.0.113.45"]
    )

    monkeypatch.setattr(
        ioc_workflow.vectorstore,
        "list_engagement_files",
        list_files,
    )

    monkeypatch.setattr(
        ioc_workflow.vectorstore,
        "get_document_chunks",
        get_chunks,
    )

    result = ioc_workflow.collect_engagement_indicators(
        "engagement-a"
    )

    list_files.assert_called_once_with("engagement-a")

    get_chunks.assert_called_once_with(
        "engagement-a", "incident.txt"
    )

    assert "203.0.113.45" in result["indicators"]["ipv4"]


def test_no_uploaded_documents(monkeypatch):
    monkeypatch.setattr(
        ioc_workflow.vectorstore,
        "list_engagement_files",
        lambda engagement_id: [],
    )

    reply = ioc_workflow.build_ioc_reply("engagement-a")

    assert "No uploaded documents" in reply


def test_no_indicators_found(monkeypatch):
    monkeypatch.setattr(
        ioc_workflow.vectorstore,
        "list_engagement_files",
        lambda engagement_id: ["notes.txt"],
    )

    monkeypatch.setattr(
        ioc_workflow.vectorstore,
        "get_document_chunks",
        lambda engagement_id, filename: [
            "This document contains general meeting notes."
        ],
    )

    reply = ioc_workflow.build_ioc_reply("engagement-a")

    assert "Unique candidate indicators:** 0" in reply
    assert "No supported indicators" in reply


def test_ioc_reply_source_and_guidance(monkeypatch):
    monkeypatch.setattr(
        ioc_workflow.vectorstore,
        "list_engagement_files",
        lambda engagement_id: ["incident.txt"],
    )

    monkeypatch.setattr(
        ioc_workflow.vectorstore,
        "get_document_chunks",
        lambda engagement_id, filename: [
            "Observed IP: 203.0.113.45"
        ],
    )

    reply = ioc_workflow.build_ioc_reply("engagement-a")

    assert "IOC Extraction Results" in reply
    assert "203.0.113.45" in reply
    assert "incident.txt" in reply
    assert "not confirmed malicious IOCs" in reply
    assert "without live network scanning" in reply


def test_ioc_chat_endpoint(monkeypatch):
    monkeypatch.setattr(
        chat_router, "_require_engagement", Mock()
    )

    persist = AsyncMock()

    monkeypatch.setattr(
        chat_router, "_persist_turn", persist
    )

    workflow = Mock(return_value="IOC extraction completed")

    monkeypatch.setattr(
        chat_router, "build_ioc_reply", workflow
    )

    model = AsyncMock()

    monkeypatch.setattr(chat_router, "chat", model)

    request = chat_router.ChatRequest(
        engagement_id="engagement-a",
        message="Extract all IOCs.",
    )

    result = asyncio.run(
        chat_router.chat_endpoint(request)
    )

    assert result["reply"] == "IOC extraction completed"

    workflow.assert_called_once_with("engagement-a")
    model.assert_not_called()

    persist.assert_awaited_once_with(
        "engagement-a",
        "Extract all IOCs.",
        "IOC extraction completed",
    )


def test_ioc_stream_endpoint(monkeypatch):
    monkeypatch.setattr(
        chat_router, "_require_engagement", Mock()
    )

    monkeypatch.setattr(
        chat_router, "_persist_turn", AsyncMock()
    )

    workflow = Mock(return_value="IOC extraction completed")

    monkeypatch.setattr(
        chat_router, "build_ioc_reply", workflow
    )

    model = Mock()

    monkeypatch.setattr(
        chat_router, "chat_stream", model
    )

    async def run():
        request = chat_router.ChatRequest(
            engagement_id="engagement-a",
            message="Extract all IOCs.",
        )

        response = await chat_router.chat_stream_endpoint(
            request
        )

        chunks = []

        async for chunk in response.body_iterator:
            chunks.append(chunk)

        return "".join(chunks)

    assert asyncio.run(run()) == "IOC extraction completed"

    workflow.assert_called_once_with("engagement-a")
    model.assert_not_called()


def test_orchestrator_ioc_workflow(monkeypatch):
    orchestrator = Orchestrator()

    monkeypatch.setattr(
        orchestrator,
        "active_engagement",
        lambda: {"id": "engagement-a"},
    )

    workflow = Mock(return_value="IOC extraction completed")

    monkeypatch.setattr(
        ioc_workflow, "build_ioc_reply", workflow
    )

    model = Mock()

    monkeypatch.setattr(
        orchestrator, "_chat", model
    )

    result = orchestrator.chat_turn("Extract all IOCs.")

    assert result["kind"] == "chat"
    assert result["text"] == "IOC extraction completed"

    workflow.assert_called_once_with("engagement-a")
    model.assert_not_called()

def test_orchestrator_report_routing_priority(monkeypatch):
    orchestrator = Orchestrator()

    monkeypatch.setattr(
        orchestrator,
        "active_engagement",
        lambda: {"id": "engagement-a"},
    )

    monkeypatch.setattr(
        ioc_workflow,
        "is_ioc_request",
        Mock(return_value=True),
    )

    workflow = Mock(return_value="IOC extraction completed")

    monkeypatch.setattr(
        ioc_workflow,
        "build_ioc_reply",
        workflow,
    )

    report = Mock(return_value="Report generated")

    monkeypatch.setattr(
        orchestrator,
        "generate_report",
        report,
    )

    message = "Generate a DOCX security report and list IOCs."

    monkeypatch.setattr(
        "server.orchestration.detect_report_request",
        Mock(return_value="docx"),
    )

    result = orchestrator.chat_turn(message)

    assert result["kind"] == "report"
    assert result["text"] == "Report generated"

    report.assert_called_once_with(
        "engagement-a",
        "docx",
        message,
    )

    workflow.assert_not_called()
