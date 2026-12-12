"""An editor that re-attaches while another surface's turn runs is attached, not refused.

bb restarts its ACP bridge on a Stop, so the next ``session/load`` carries a changed editor MCP config
(fresh token, fresh tools file). The owner's ``editor_mcp`` re-bind is idle-only, so while a turn the
editor never started is running (a background-process notice admitted right after the Stop) it answers
``session_busy``. Refusing the attach hid that running turn from the editor and refused every prompt
until it ended; the attach must succeed on the session's current servers and re-bind before the
editor's own next submit.
"""
import asyncio
from unittest.mock import AsyncMock

import pytest
from acp.schema import EnvVariable, McpServerStdio

from acp_adapter.gateway_server import GatewayACPAgent
from hermes_cli.gateway_client import GatewayRPCError


def _snapshot():
    return {'session_id': 's', 'messages': [], 'prompts': [], 'pending': [], 'replay_epoch': 'e',
            'last_sequence': 10, 'execution_generation': 1, 'revision': 1, 'info': {}}


def _agent(monkeypatch, busy_mutations):
    monkeypatch.setattr('acp_adapter.catalog.logical_session_id', lambda db, held: 's')
    monkeypatch.setattr('acp_adapter.gateway_session_meta.model_state', lambda info: None)
    monkeypatch.setattr('acp_adapter.gateway_session_meta.provenance_meta', lambda *args: None)
    calls = []
    state = {'busy': busy_mutations, 'bound': 'old'}

    async def rpc(method, **params):
        calls.append((method, params))
        if method == 'runtime.describe':
            return {'capabilities': ['acp-session-mcp-v1']}
        if method == 'session.resume':
            editor = params.get('editor')
            if editor is not None and editor['mcp_servers'][0]['env'][0]['value'] != state['bound']:
                raise GatewayRPCError('acp_mcp_policy_conflict')
            return _snapshot()
        if method == 'session.mutate':
            if state['busy'] > 0:
                state['busy'] -= 1
                raise GatewayRPCError('session_busy')
            state['bound'] = params['payload']['mcp_servers'][0]['env'][0]['value']
            return {'status': 'applied'}
        if method == 'prompt.submit':
            return {'admission_id': 'a1', 'status': 'terminal', 'outcome': 'completed'}
        return {}

    agent = GatewayACPAgent()
    agent._conn = AsyncMock()
    gateway = type('Gateway', (), {})()
    gateway.events, gateway.rpc = asyncio.Queue(), rpc
    agent._gateway = gateway

    async def client():
        return gateway
    monkeypatch.setattr(agent, '_client', client)
    monkeypatch.setattr('acp_adapter.gateway_server.asyncio.sleep', _no_sleep)
    return agent, calls, state


_real_sleep = asyncio.sleep


async def _no_sleep(delay, *args, **kwargs):
    await _real_sleep(0)


def _servers(token):
    return [McpServerStdio(name='bridge', command='node', args=[], env=[EnvVariable(name='TOKEN', value=token)])]


@pytest.mark.asyncio
async def test_attach_during_a_foreign_turn_succeeds_and_defers_the_rebind(monkeypatch):
    agent, calls, state = _agent(monkeypatch, busy_mutations=1)
    response = await agent.load_session(cwd='/', session_id='s', mcp_servers=_servers('new'))
    assert response is not None
    assert state['bound'] == 'old', 'the busy owner must not have re-bound'
    assert 's' in agent._deferred_rebind
    assert 's' not in agent._editor_mcp, 'a reconnect must not re-attach servers the owner never bound'
    # The attach's final resume carries no editor: it subscribes to the running turn's events.
    resumes = [params for method, params in calls if method == 'session.resume']
    assert 'editor' not in resumes[-1]


@pytest.mark.asyncio
async def test_the_next_prompt_rebinds_after_the_foreign_turn_before_submitting(monkeypatch):
    agent, calls, state = _agent(monkeypatch, busy_mutations=1)
    await agent.load_session(cwd='/', session_id='s', mcp_servers=_servers('new'))
    state['busy'] = 2  # the foreign turn is still running for two more checks

    async def settle(*args, **kwargs):
        return 'a1'
    monkeypatch.setattr(agent, '_admission_from_receipt', settle)
    monkeypatch.setattr(agent, '_after_ack', AsyncMock())
    agent._terminals['a1'] = {'outcome': 'completed'}
    await agent.prompt(prompt=[{'type': 'text', 'text': 'hi'}], session_id='s')
    order = [method for method, _ in calls]
    assert state['bound'] == 'new'
    assert order.index('prompt.submit') > max(i for i, m in enumerate(order) if m == 'session.mutate')
    assert 's' not in agent._deferred_rebind and agent._editor_mcp['s']['mcp_servers'][0]['env'][0]['value'] == 'new'


@pytest.mark.asyncio
async def test_a_stop_while_waiting_for_the_rebind_submits_nothing(monkeypatch):
    agent, calls, state = _agent(monkeypatch, busy_mutations=1)
    await agent.load_session(cwd='/', session_id='s', mcp_servers=_servers('new'))
    state['busy'] = 10 ** 6
    prompting = asyncio.create_task(agent.prompt(prompt=[{'type': 'text', 'text': 'hi'}], session_id='s'))
    for _ in range(20):
        await _real_sleep(0)
    await agent.cancel(session_id='s')
    response = await asyncio.wait_for(prompting, 5)
    assert response.stop_reason == 'cancelled'
    assert 'prompt.submit' not in [method for method, _ in calls]
    assert 's' in agent._deferred_rebind, 'the re-bind still waits for the next prompt'


@pytest.mark.asyncio
async def test_other_rebind_refusals_still_fail_the_attach(monkeypatch):
    agent, _calls, _state = _agent(monkeypatch, busy_mutations=0)

    async def refuse(*args, **kwargs):
        raise GatewayRPCError('permission_denied')
    monkeypatch.setattr(agent, '_rebind_editor_mcp', refuse)
    with pytest.raises(GatewayRPCError, match='permission_denied'):
        await agent.load_session(cwd='/', session_id='s', mcp_servers=_servers('new'))
