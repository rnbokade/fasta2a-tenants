"""This module defines the Storage class, which is responsible for storing and retrieving tasks."""

from __future__ import annotations as _annotations

import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Generic

from typing_extensions import TypeVar

from .schema import Artifact, Message, Task, TaskState, TaskStatus

ContextT = TypeVar('ContextT', default=Any)


class Storage(ABC, Generic[ContextT]):
    """A storage to retrieve and save tasks, as well as retrieve and save context.

    The storage serves two purposes:
    1. Task storage: Stores tasks in A2A protocol format with their status, artifacts, and message history
    2. Context storage: Stores conversation context in a format optimized for the specific agent implementation
    """

    @abstractmethod
    async def load_task(self, agent_id: str, task_id: str, history_length: int | None = None) -> Task | None:
        """Load a task from storage.

        If the task is not found, return None.
        """

    @abstractmethod
    async def submit_task(self, agent_id: str, context_id: str, message: Message) -> Task:
        """Submit a task to storage."""

    @abstractmethod
    async def update_task(
        self,
        agent_id: str,
        task_id: str,
        state: TaskState,
        new_artifacts: list[Artifact] | None = None,
        new_messages: list[Message] | None = None,
    ) -> Task:
        """Update the state of a task. Appends artifacts and messages, if specified."""

    @abstractmethod
    async def load_context(self, agent_id: str, context_id: str) -> ContextT | None:
        """Retrieve the stored context given the `context_id`."""

    @abstractmethod
    async def update_context(self, agent_id: str, context_id: str, context: ContextT) -> None:
        """Updates the context for a `context_id`.

        Implementing agent can decide what to store in context.
        """


class InMemoryStorage(Storage[ContextT]):
    """A storage to retrieve and save tasks in memory."""

    def __init__(self):
        self.tasks: dict[str, dict[str, Task]] = {}
        self.contexts: dict[str, dict[str, ContextT]] = {}

    async def load_task(self, agent_id: str, task_id: str, history_length: int | None = None) -> Task | None:
        """Load a task from memory.

        Args:
            agent_id: The id of the agent.
            task_id: The id of the task to load.
            history_length: The number of messages to return in the history.

        Returns:
            The task.
        """
        if agent_id not in self.tasks:
            return None
        if task_id not in self.tasks[agent_id]:
            return None

        task = self.tasks[agent_id][task_id]
        if history_length and 'history' in task:
            task['history'] = task['history'][-history_length:]
        return task

    async def submit_task(self, agent_id: str, context_id: str, message: Message) -> Task:
        """Submit a task to storage."""
        # Generate a unique task ID
        task_id = str(uuid.uuid4())

        # Add IDs to the message for A2A protocol
        message['task_id'] = task_id
        message['context_id'] = context_id

        task_status = TaskStatus(state='submitted', timestamp=datetime.now().isoformat())
        task = Task(id=task_id, context_id=context_id, kind='task', status=task_status, history=[message])

        if agent_id not in self.tasks:
            self.tasks[agent_id] = {}
        self.tasks[agent_id][task_id] = task

        return task

    async def update_task(
        self,
        agent_id: str,
        task_id: str,
        state: TaskState,
        new_artifacts: list[Artifact] | None = None,
        new_messages: list[Message] | None = None,
    ) -> Task:
        """Update the state of a task."""
        if agent_id not in self.tasks or task_id not in self.tasks[agent_id]:
            raise ValueError(f'Task {task_id} not found for agent {agent_id}')

        task = self.tasks[agent_id][task_id]
        task['status'] = TaskStatus(state=state, timestamp=datetime.now().isoformat())

        if new_artifacts:
            if 'artifacts' not in task:
                task['artifacts'] = []
            task['artifacts'].extend(new_artifacts)

        if new_messages:
            if 'history' not in task:
                task['history'] = []
            # Add IDs to messages for consistency
            for message in new_messages:
                message['task_id'] = task_id
                message['context_id'] = task['context_id']
                task['history'].append(message)

        return task

    async def update_context(self, agent_id: str, context_id: str, context: ContextT) -> None:
        """Updates the context given the `context_id`."""
        if agent_id not in self.contexts:
            self.contexts[agent_id] = {}
        self.contexts[agent_id][context_id] = context

    async def load_context(self, agent_id: str, context_id: str) -> ContextT | None:
        """Retrieve the stored context given the `context_id`."""
        if agent_id not in self.contexts:
            return None
        return self.contexts[agent_id].get(context_id)
