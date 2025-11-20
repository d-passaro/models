"""Demo script showing MCTS agent playing Tic-Tac-Toe."""

import jax
from environment import TicTacToeEnvironment, TicTacToeState
from mcts_agent import MCTSAgent, RandomAgent


def play_game(agent1, agent2, env: TicTacToeEnvironment, verbose: bool = True):
    """Play a single game between two agents.

    Args:
        agent1: Agent playing as X (player 1)
        agent2: Agent playing as O (player 2)
        env: Game environment
        verbose: Whether to print game progress

    Returns:
        Winner: 1 for agent1, -1 for agent2, 0 for draw
    """
    state = env.initial_state()

    if verbose:
        print("\n" + "="*40)
        print("Starting new game!")
        print("="*40)
        print(env.render(state))

    move_count = 0
    while not state.terminal:
        # Get action from current player
        if state.current_player == 1:
            if isinstance(agent1, MCTSAgent):
                action, probs = agent1.get_action(state)
                if verbose:
                    print(f"\nMCTS action probabilities: {probs}")
            else:
                action = agent1.get_action(state)
        else:
            if isinstance(agent2, MCTSAgent):
                action, probs = agent2.get_action(state)
                if verbose:
                    print(f"\nMCTS action probabilities: {probs}")
            else:
                action = agent2.get_action(state)

        # Take action
        state = env.step(state, action)
        move_count += 1

        if verbose:
            player_symbol = 'X' if state.current_player == -1 else 'O'  # Switched because player changed
            print(f"\nMove {move_count}: Player {player_symbol} plays position {action}")
            print(env.render(state))

    if verbose:
        print("\n" + "="*40)
        print("Game Over!")
        print("="*40)

    return float(state.winner)


def run_tournament(agent1, agent2, env: TicTacToeEnvironment, num_games: int = 10):
    """Run a tournament between two agents.

    Args:
        agent1: First agent
        agent2: Second agent
        env: Game environment
        num_games: Number of games to play

    Returns:
        Tuple of (agent1_wins, agent2_wins, draws)
    """
    agent1_wins = 0
    agent2_wins = 0
    draws = 0

    print(f"\n{'='*50}")
    print(f"Running tournament: {num_games} games")
    print(f"{'='*50}")

    for i in range(num_games):
        # Alternate who goes first
        if i % 2 == 0:
            winner = play_game(agent1, agent2, env, verbose=False)
            if winner == 1:
                agent1_wins += 1
            elif winner == -1:
                agent2_wins += 1
            else:
                draws += 1
        else:
            winner = play_game(agent2, agent1, env, verbose=False)
            if winner == 1:
                agent2_wins += 1
            elif winner == -1:
                agent1_wins += 1
            else:
                draws += 1

        if (i + 1) % 5 == 0:
            print(f"Completed {i + 1}/{num_games} games...")

    print(f"\n{'='*50}")
    print("Tournament Results:")
    print(f"{'='*50}")
    print(f"Agent 1 (MCTS) wins: {agent1_wins}")
    print(f"Agent 2 (Random) wins: {agent2_wins}")
    print(f"Draws: {draws}")
    print(f"Win rate: {agent1_wins / num_games * 100:.1f}%")
    print(f"{'='*50}\n")

    return agent1_wins, agent2_wins, draws


def main():
    """Main demo function."""
    print("\n" + "="*60)
    print("MCTS with mctx - Tic-Tac-Toe Demo")
    print("="*60)

    # Create environment
    env = TicTacToeEnvironment()

    # Create agents
    print("\nInitializing agents...")
    mcts_agent = MCTSAgent(
        env=env,
        num_simulations=50,  # Number of MCTS simulations
        max_depth=9,  # Maximum game length
        temperature=0.5,  # Lower = more deterministic
        rng_seed=42
    )

    random_agent = RandomAgent(env=env, rng_seed=123)

    print("MCTS Agent: 50 simulations per move")
    print("Random Agent: Chooses randomly from legal moves")

    # Play a single game with visualization
    print("\n" + "="*60)
    print("Demo Game: MCTS vs Random")
    print("="*60)
    play_game(mcts_agent, random_agent, env, verbose=True)

    # Run tournament
    print("\n" + "="*60)
    print("Running Tournament")
    print("="*60)
    run_tournament(mcts_agent, random_agent, env, num_games=20)

    # Demo: MCTS agent plays against itself
    print("\n" + "="*60)
    print("Demo Game: MCTS vs MCTS (self-play)")
    print("="*60)

    mcts_agent2 = MCTSAgent(
        env=env,
        num_simulations=50,
        max_depth=9,
        temperature=0.5,
        rng_seed=999
    )

    play_game(mcts_agent, mcts_agent2, env, verbose=True)

    print("\n" + "="*60)
    print("Demo Complete!")
    print("="*60)
    print("\nKey takeaways:")
    print("- MCTS explores the game tree to find strong moves")
    print("- Higher num_simulations = stronger play but slower")
    print("- The agent learns optimal play through tree search")
    print("- Action probabilities show how confident MCTS is")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
