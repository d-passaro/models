"""MCTS agent using the mctx library."""

import jax
import jax.numpy as jnp
import mctx
import chex
from typing import Tuple
from environment import TicTacToeEnvironment, TicTacToeState


class MCTSAgent:
    """MCTS agent for Tic-Tac-Toe using mctx."""

    def __init__(
        self,
        env: TicTacToeEnvironment,
        num_simulations: int = 100,
        max_depth: int = 10,
        temperature: float = 1.0,
        rng_seed: int = 42
    ):
        """Initialize the MCTS agent.

        Args:
            env: The game environment
            num_simulations: Number of MCTS simulations to run
            max_depth: Maximum depth for MCTS search
            temperature: Temperature for action selection (higher = more random)
            rng_seed: Random seed for reproducibility
        """
        self.env = env
        self.num_simulations = num_simulations
        self.max_depth = max_depth
        self.temperature = temperature
        self.rng = jax.random.PRNGKey(rng_seed)

    def _add_batch_dim(self, state: TicTacToeState) -> TicTacToeState:
        """Add batch dimension to state for mctx compatibility.

        Args:
            state: Single state without batch dimension

        Returns:
            State with batch dimension added to all fields
        """
        return TicTacToeState(
            board=state.board[None, :, :],  # (3, 3) -> (1, 3, 3)
            current_player=jnp.array([state.current_player]),  # scalar -> (1,)
            terminal=jnp.array([state.terminal]),  # scalar -> (1,)
            winner=jnp.array([state.winner])  # scalar -> (1,)
        )

    def _remove_batch_dim(self, state: TicTacToeState) -> TicTacToeState:
        """Remove batch dimension from state.

        Args:
            state: Batched state

        Returns:
            State without batch dimension
        """
        return TicTacToeState(
            board=state.board[0],  # (1, 3, 3) -> (3, 3)
            current_player=state.current_player[0],  # (1,) -> scalar
            terminal=state.terminal[0],  # (1,) -> scalar
            winner=state.winner[0]  # (1,) -> scalar
        )

    def get_action(self, state: TicTacToeState) -> Tuple[int, chex.Array]:
        """Get the best action using MCTS.

        Args:
            state: Current game state

        Returns:
            Tuple of (action, action_probabilities)
        """
        # Split RNG key
        self.rng, search_rng = jax.random.split(self.rng)

        # Define the root of the search tree
        root = self._make_root(state)

        # Run MCTS using muzero_policy
        invalid_actions = 1 - self.env.legal_actions(state)
        policy_output = mctx.muzero_policy(
            params=None,  # We don't have learned parameters in this simple example
            rng_key=search_rng,
            root=root,
            recurrent_fn=self._make_recurrent_fn(),
            num_simulations=self.num_simulations,
            max_depth=self.max_depth,
            temperature=self.temperature,
            invalid_actions=invalid_actions[None, :],  # Add batch dimension
        )

        # Get action probabilities from visit counts (remove batch dimension)
        action_probs = policy_output.action_weights[0]

        # Sample action (or take argmax for deterministic play)
        if self.temperature > 0:
            self.rng, action_rng = jax.random.split(self.rng)
            action = jax.random.choice(action_rng, self.env.num_actions, p=action_probs)
        else:
            action = jnp.argmax(action_probs)

        return int(action), action_probs

    def _make_root(self, state: TicTacToeState) -> mctx.RootFnOutput:
        """Create the root node for MCTS.

        Args:
            state: Current game state

        Returns:
            Root node output for mctx
        """
        # For simplicity, use uniform prior over legal actions
        legal_actions = self.env.legal_actions(state)
        num_legal = jnp.sum(legal_actions)

        # Prior probabilities (uniform over legal actions)
        prior_logits = jnp.where(
            legal_actions > 0,
            jnp.log(legal_actions / (num_legal + 1e-8)),
            -1e9  # Very negative logit for illegal actions
        )

        # Value estimate (simple heuristic: 0 for non-terminal, reward for terminal)
        value = self.env.rewards(state)

        # Embedding is the state itself with batch dimension
        embedding = self._add_batch_dim(state)

        return mctx.RootFnOutput(
            prior_logits=prior_logits[None, :],  # Add batch dimension
            value=jnp.array([value]),  # Add batch dimension
            embedding=embedding
        )

    def _make_recurrent_fn(self):
        """Create the recurrent function for MCTS node expansion.

        Returns:
            Function that takes (params, rng, action, embedding) and returns RecurrentFnOutput
        """
        def recurrent_fn(params, rng, action, embedding):
            """Recurrent function that defines the transition dynamics.

            Args:
                params: Model parameters (unused in this simple example)
                rng: Random key
                action: Action to take
                embedding: Current state embedding (batched)

            Returns:
                RecurrentFnOutput with next state information
            """
            # Extract state from embedding (remove batch dimension)
            state = self._remove_batch_dim(embedding)

            # Apply action to get next state
            next_state = self.env.step(state, action)

            # Compute prior for next state
            legal_actions = self.env.legal_actions(next_state)
            num_legal = jnp.sum(legal_actions)

            prior_logits = jnp.where(
                legal_actions > 0,
                jnp.log(legal_actions / (num_legal + 1e-8)),
                -1e9
            )

            # Get reward and value
            reward = self.env.rewards(next_state)

            # Discount factor (1.0 for this simple game)
            discount = jnp.where(next_state.terminal, 0.0, 1.0)

            # Add batch dimension to next_state for embedding
            next_embedding = self._add_batch_dim(next_state)

            recurrent_output = mctx.RecurrentFnOutput(
                reward=jnp.array([reward]),  # Add batch dimension
                discount=jnp.array([discount]),  # Add batch dimension
                prior_logits=prior_logits[None, :],  # Add batch dimension
                value=jnp.array([reward]),  # Use reward as value estimate, add batch dimension
            )

            return recurrent_output, next_embedding

        return recurrent_fn


class RandomAgent:
    """Random agent for comparison."""

    def __init__(self, env: TicTacToeEnvironment, rng_seed: int = 42):
        """Initialize random agent.

        Args:
            env: The game environment
            rng_seed: Random seed
        """
        self.env = env
        self.rng = jax.random.PRNGKey(rng_seed)

    def get_action(self, state: TicTacToeState) -> int:
        """Get a random legal action.

        Args:
            state: Current game state

        Returns:
            Random legal action
        """
        legal_actions = self.env.legal_actions(state)
        legal_indices = jnp.where(legal_actions > 0)[0]

        self.rng, action_rng = jax.random.split(self.rng)
        action_idx = jax.random.choice(action_rng, len(legal_indices))

        return int(legal_indices[action_idx])
