"""Custom Tic-Tac-Toe environment for MCTS with mctx."""

import jax
import jax.numpy as jnp
import chex
from typing import NamedTuple


class TicTacToeState(NamedTuple):
    """State of the Tic-Tac-Toe game.

    Attributes:
        board: 3x3 board where 0=empty, 1=player 1, -1=player 2
        current_player: 1 for player 1, -1 for player 2
        terminal: Whether the game is over
        winner: 0 for draw, 1 for player 1 win, -1 for player 2 win
    """
    board: chex.Array  # shape (3, 3)
    current_player: chex.Array  # scalar: 1 or -1
    terminal: chex.Array  # scalar bool
    winner: chex.Array  # scalar: 0, 1, or -1


class TicTacToeEnvironment:
    """Tic-Tac-Toe environment compatible with mctx."""

    def __init__(self):
        self.num_actions = 9  # 3x3 grid
        self.board_size = 3

    def initial_state(self) -> TicTacToeState:
        """Return the initial game state."""
        return TicTacToeState(
            board=jnp.zeros((3, 3), dtype=jnp.float32),
            current_player=jnp.array(1, dtype=jnp.float32),
            terminal=jnp.array(False),
            winner=jnp.array(0, dtype=jnp.float32)
        )

    def step(self, state: TicTacToeState, action: int) -> TicTacToeState:
        """Apply an action to the state.

        Args:
            state: Current game state
            action: Action to take (0-8, representing positions on 3x3 board)

        Returns:
            New game state after applying the action
        """
        # Convert action to board coordinates
        row = action // 3
        col = action % 3

        # Update board
        new_board = state.board.at[row, col].set(state.current_player)

        # Check for winner or draw
        winner = self._check_winner(new_board)
        terminal = (winner != 0) | jnp.all(new_board != 0)

        # Switch player
        new_player = -state.current_player

        return TicTacToeState(
            board=new_board,
            current_player=new_player,
            terminal=terminal,
            winner=winner
        )

    def legal_actions(self, state: TicTacToeState) -> chex.Array:
        """Return mask of legal actions (1 for legal, 0 for illegal).

        Args:
            state: Current game state

        Returns:
            Array of shape (9,) with 1s for legal moves and 0s for illegal moves
        """
        flat_board = state.board.flatten()
        legal = (flat_board == 0).astype(jnp.float32)

        # If terminal, no legal actions
        legal = jnp.where(state.terminal, jnp.zeros_like(legal), legal)

        return legal

    def _check_winner(self, board: chex.Array) -> chex.Array:
        """Check if there's a winner on the board.

        Args:
            board: Current board state (3x3)

        Returns:
            1 if player 1 wins, -1 if player 2 wins, 0 otherwise
        """
        # Check rows
        row_sums = jnp.sum(board, axis=1)
        row_win = jnp.any(jnp.abs(row_sums) == 3)
        row_winner = jnp.sum(row_sums * (jnp.abs(row_sums) == 3))

        # Check columns
        col_sums = jnp.sum(board, axis=0)
        col_win = jnp.any(jnp.abs(col_sums) == 3)
        col_winner = jnp.sum(col_sums * (jnp.abs(col_sums) == 3))

        # Check diagonals
        diag1_sum = jnp.trace(board)
        diag1_win = jnp.abs(diag1_sum) == 3
        diag1_winner = diag1_sum * diag1_win

        diag2_sum = jnp.trace(jnp.fliplr(board))
        diag2_win = jnp.abs(diag2_sum) == 3
        diag2_winner = diag2_sum * diag2_win

        # Combine all checks
        winner = jnp.where(
            row_win, row_winner,
            jnp.where(
                col_win, col_winner,
                jnp.where(
                    diag1_win, diag1_winner,
                    jnp.where(diag2_win, diag2_winner, 0)
                )
            )
        )

        return winner

    def rewards(self, state: TicTacToeState) -> chex.Array:
        """Get reward for the current player.

        Args:
            state: Current game state

        Returns:
            Reward: 1 for win, -1 for loss, 0 for draw/ongoing
        """
        # Reward is from perspective of current player
        # If there's a winner and game is terminal
        reward = jnp.where(
            state.terminal & (state.winner != 0),
            -state.winner * state.current_player,  # Negative because we switched players
            0.0
        )

        return reward

    def render(self, state: TicTacToeState) -> str:
        """Render the board as a string.

        Args:
            state: Current game state

        Returns:
            String representation of the board
        """
        symbols = {0: '.', 1: 'X', -1: 'O'}
        lines = []
        lines.append("\n  0 1 2")
        for i in range(3):
            row_str = f"{i} "
            for j in range(3):
                val = float(state.board[i, j])
                row_str += symbols[val] + " "
            lines.append(row_str)

        if state.terminal:
            if state.winner == 1:
                lines.append("\nPlayer X wins!")
            elif state.winner == -1:
                lines.append("\nPlayer O wins!")
            else:
                lines.append("\nDraw!")
        else:
            current = 'X' if state.current_player == 1 else 'O'
            lines.append(f"\nCurrent player: {current}")

        return "\n".join(lines)
