from fasta2a import FastA2A
from fasta2a.storage import InMemoryStorage
from fasta2a.broker import InMemoryBroker
from fasta2a.schema import AgentCard

def agent_card_getter(agent_id: str):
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

storage = InMemoryStorage()
broker = InMemoryBroker()

app = FastA2A(
    storage=storage,
    broker=broker,
    agent_card_getter=agent_card_getter,
    docs_url='/docs'
)
