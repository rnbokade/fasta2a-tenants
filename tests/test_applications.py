from __future__ import annotations as _annotations

from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from asgi_lifespan import LifespanManager
from inline_snapshot import snapshot

from fasta2a.applications import FastA2A
from fasta2a.broker import InMemoryBroker
from fasta2a.schema import AgentCard
from fasta2a.storage import InMemoryStorage

pytestmark = pytest.mark.anyio


@asynccontextmanager
async def create_test_client(app: FastA2A):
    async with LifespanManager(app=app) as manager:
        transport = httpx.ASGITransport(app=manager.app)
        async with httpx.AsyncClient(transport=transport, base_url='http://testclient') as client:
            yield client


async def test_agent_card():
    app = FastA2A(storage=InMemoryStorage(), broker=InMemoryBroker())
    async with create_test_client(app) as client:
        # Test with a specific agent ID
        response = await client.get('/my-agent/.well-known/agent-card.json')
        assert response.status_code == 200
        assert response.json() == snapshot(
            {
                'name': 'My Agent',
                'description': 'An AI agent exposed as an A2A agent.',
                'url': 'http://localhost:8000',
                'version': '1.0.0',
                'protocolVersion': '0.3.0',
                'skills': [],
                'defaultInputModes': ['application/json'],
                'defaultOutputModes': ['application/json'],
                'capabilities': {
                    'streaming': False,
                    'pushNotifications': False,
                    'stateTransitionHistory': False,
                },
            }
        )

        # Verify root endpoint is gone (404)
        response = await client.get('/.well-known/agent-card.json')
        assert response.status_code == 404


async def test_dynamic_agent_card():
    def agent_card_getter(agent_id: str) -> AgentCard:
        return AgentCard(
            name=f'Agent {agent_id}',
            description=f'Description for {agent_id}',
            url=f'http://localhost:8000/{agent_id}',
            version='1.0.0',
            protocol_version='0.3.0',
            skills=[],
            default_input_modes=['application/json'],
            default_output_modes=['application/json'],
            capabilities={
                'streaming': False,
                'push_notifications': False,
                'state_transition_history': False,
            },
        )

    app = FastA2A(
        storage=InMemoryStorage(),
        broker=InMemoryBroker(),
        agent_card_getter=agent_card_getter,
    )
    async with create_test_client(app) as client:
        response = await client.get('/agent1/.well-known/agent-card.json')
        assert response.status_code == 200
        assert response.json()['name'] == 'Agent agent1'

        response = await client.get('/agent2/.well-known/agent-card.json')
        assert response.status_code == 200
        assert response.json()['name'] == 'Agent agent2'


class TestDocsEndpoint:
    async def test_docs_endpoint_default(self):
        app = FastA2A(storage=InMemoryStorage(), broker=InMemoryBroker())
        async with create_test_client(app) as client:
            # Default is /docs, so it should be available at /{agent_id}/docs
            response = await client.get('/agent1/docs')
            assert response.status_code == 200

            # Root docs should be 307 (redirect to /docs/) because it matches /{agent_id}/
            response = await client.get('/docs', follow_redirects=False)
            assert response.status_code == 307

    async def test_docs_endpoint_custom_url(self):
        app = FastA2A(storage=InMemoryStorage(), broker=InMemoryBroker(), docs_url='/custom-docs')
        async with create_test_client(app) as client:
            response = await client.get('/agent1/custom-docs')
            assert response.status_code == 200

    async def test_docs_endpoint_disabled(self):
        app = FastA2A(storage=InMemoryStorage(), broker=InMemoryBroker(), docs_url=None)
        async with create_test_client(app) as client:
            response = await client.get('/agent1/docs')
            assert response.status_code == 404

