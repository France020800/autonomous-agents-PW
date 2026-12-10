"""Punto di ingresso per gli esperimenti del progetto."""

from __future__ import annotations

import argparse

from mas_formation.experiments import (
    FormationGoalExperimentResult,
    LeaderFollowerExperimentResult,
    export_interactive_html,
    plot_basic_formation_result,
    run_basic_formation_experiment,
    run_dynamic_navigation_experiment,
    run_formation_goal_experiment,
    run_leader_follower_experiment,
    run_moving_obstacle_experiment,
    run_static_obstacle_experiment,
    show_interactive_simulation,
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Esperimenti per il controllo di formazione MAS.")
    parser.add_argument("--dt", type=float, default=0.01, help="Passo di integrazione [s].")
    parser.add_argument("--duration", type=float, default=25.0, help="Durata della simulazione [s].")
    parser.add_argument(
        "--experiment",
        choices=("formation", "formation-goal", "leader-follower", "static-obstacles", "moving-obstacles", "dynamic-navigation"),
        default="static-obstacles",
        help="Esperimento: formazione, navigazione baricentrica o leader-follower, ostacoli fissi o mobili.",
    )
    parser.add_argument(
        "--agent-count", type=int, default=3,
        help="Numero di agenti del MAS (intero >= 3, disposti su un poligono regolare).",
    )
    parser.add_argument(
        "--goal-distance", type=float, default=8.0,
        help="Distanza iniziale del goal dal baricentro (dal leader in leader-follower) [m].",
    )
    parser.add_argument(
        "--obstacle-count", type=int,
        help="Ostacoli fissi: static-obstacles (1–5, default 3), leader-follower (0–5, default 1)."
    )
    parser.add_argument(
        "--moving-obstacle-count", type=int, default=1,
        help="Ostacoli mobili (1–3, default 1; anche 0 in leader-follower).",
    )
    parser.add_argument(
        "--prediction-horizon", type=float, default=1.5,
        help="Orizzonte temporale di predizione per ostacoli mobili [s] (0 per avoidance reattivo).",
    )
    parser.add_argument(
        "--prediction-steps", type=int, default=10,
        help="Numero di campioni futuri nell'orizzonte di predizione degli ostacoli mobili.",
    )
    parser.add_argument(
        "--form-up", action="store_true",
        help="In leader-follower, parte fuori formazione e abilita la navigazione dopo le conferme locali.",
    )
    parser.add_argument("--save", type=str, help="Percorso opzionale in cui salvare il grafico.")
    parser.add_argument("--export-html", type=str, help="Esporta una pagina HTML autonoma con slider e riproduzione.")
    parser.add_argument("--seed", type=int, help="Seed opzionale per rendere riproducibili le posizioni iniziali.")
    parser.add_argument("--no-plot", action="store_true", help="Esegue l'esperimento senza aprire il grafico.")
    parser.add_argument(
        "--interactive", action="store_true",
        help="Mostra un grafico interattivo con slider temporale invece dei grafici statici.",
    )
    arguments = parser.parse_args()
    if arguments.form_up and arguments.experiment != "leader-follower":
        parser.error("--form-up è disponibile solo con --experiment leader-follower.")
    return arguments


def main() -> None:
    arguments = parse_arguments()
    if arguments.experiment == "formation":
        result = run_basic_formation_experiment(
            dt=arguments.dt,
            duration=arguments.duration,
            seed=arguments.seed,
            agent_count=arguments.agent_count,
        )
    elif arguments.experiment == "formation-goal":
        result = run_formation_goal_experiment(
            dt=arguments.dt,
            duration=arguments.duration,
            seed=arguments.seed,
            goal_distance=arguments.goal_distance,
            agent_count=arguments.agent_count,
        )
    elif arguments.experiment == "leader-follower":
        result = run_leader_follower_experiment(
            dt=arguments.dt,
            duration=arguments.duration,
            seed=arguments.seed,
            goal_distance=arguments.goal_distance,
            agent_count=arguments.agent_count,
            obstacle_count=1 if arguments.obstacle_count is None else arguments.obstacle_count,
            moving_obstacle_count=arguments.moving_obstacle_count,
            form_up=arguments.form_up,
            prediction_horizon=arguments.prediction_horizon,
            prediction_steps=arguments.prediction_steps,
        )
    elif arguments.experiment == "dynamic-navigation":
        result = run_dynamic_navigation_experiment(
            dt=arguments.dt,
            duration=arguments.duration,
            seed=arguments.seed,
            goal_distance=arguments.goal_distance,
            moving_obstacle_count=arguments.moving_obstacle_count,
            prediction_horizon=arguments.prediction_horizon,
            prediction_steps=arguments.prediction_steps,
            agent_count=arguments.agent_count,
        )
    elif arguments.experiment == "static-obstacles":
        result = run_static_obstacle_experiment(
            dt=arguments.dt,
            duration=arguments.duration,
            seed=arguments.seed,
            goal_distance=arguments.goal_distance,
            obstacle_count=3 if arguments.obstacle_count is None else arguments.obstacle_count,
            agent_count=arguments.agent_count,
        )
    else:
        result = run_moving_obstacle_experiment(
            dt=arguments.dt,
            duration=arguments.duration,
            moving_obstacle_count=arguments.moving_obstacle_count,
            seed=arguments.seed,
            prediction_horizon=arguments.prediction_horizon,
            prediction_steps=arguments.prediction_steps,
            agent_count=arguments.agent_count,
        )
    final_positions = {
        identifier: result.final_positions[index]
        for index, identifier in enumerate(result.agent_ids)
    }
    errors = result.formation.distance_errors(final_positions)

    print("Esperimento completato.")
    print(f"Potenziale iniziale: {result.potentials[0]:.6f}")
    print(f"Potenziale finale:   {result.potentials[-1]:.6e}")
    print("Errori finali sulle distanze [m]:")
    for edge, error in errors.items():
        print(f"  {edge}: {error:+.6e}")
    if isinstance(result, FormationGoalExperimentResult):
        if isinstance(result, LeaderFollowerExperimentResult):
            target_position = final_positions[result.leader_id]
            subject = f"del leader {result.leader_id}"
        else:
            target_position = result.final_positions.mean(axis=0)
            subject = "del baricentro"
        error = target_position - result.goal
        if result.navigation_start_time is None:
            print("Navigazione non attivata durante la simulazione.")
        else:
            print(f"Inizio navigazione: {result.navigation_start_time:.2f} s")
        print(f"Goal casuale: ({result.goal[0]:.3f}, {result.goal[1]:.3f})")
        print(f"Distanza finale {subject} dal goal: {(error @ error) ** 0.5:.6f} m")

    if arguments.export_html:
        output = export_interactive_html(result, arguments.export_html)
        print(f"Simulazione interattiva esportata in: {output}")

    if arguments.interactive:
        show_interactive_simulation(result)
    elif not arguments.no_plot:
        plot_basic_formation_result(result, save_path=arguments.save)


if __name__ == "__main__":
    main()
