# Reinforcement Learning for Pitcher Substitution Decisions

This project explores whether reinforcement learning can be used to help make one of the more interesting in-game decisions in baseball: **when to take out the current pitcher and which reliever to bring in.**

I built a custom baseball simulation environment and trained a Deep Q-Network (DQN) agent to act as the manager. Before each plate appearance, the agent decides whether to keep the current pitcher in the game or replace him with one of the available relievers. The main goal of the agent is to limit runs allowed while still accounting for some of the constraints that come with managing a pitching staff.

This project was originally completed for a reinforcement learning course at William & Mary.

## The Idea

Pitching changes are interesting because there isn't one statistic that tells a manager exactly when to make a change. The decision depends on things like:

* inning and game situation
* runners on base
* how long the current pitcher has been in the game
* strength of the current and upcoming hitters
* which relievers are still available

Instead of trying to directly predict whether a pitcher should be removed, I wanted to see whether an RL agent could learn a pitching-change policy by playing through simulated games and learning which decisions resulted in fewer runs allowed.

## Baseball Environment

I created a custom environment that simulates the defensive half of a baseball game. One step in the environment represents one plate appearance.

Before every plate appearance, the agent chooses between:

* keeping the current pitcher in
* bringing in one of six available relievers

The plate appearance is then simulated using probabilities calculated from real 2025 MLB data for Dodgers hitters and Blue Jays pitchers. The result of the plate appearance updates the runners, outs, inning, pitcher usage, and other parts of the game state.

An episode ends after the defensive half of the ninth inning.

For this version of the project, I used the Dodgers lineup and Blue Jays pitching staff from Game 7 of the 2025 World Series. This makes the environment more of a specific proof of concept than a general model for every MLB game.

## State Space

The agent gets information about the current game situation before making each decision, including:

* outs
* runners on first, second, and third
* score differential
* current pitcher
* current position in the batting order
* batters faced by the current pitcher
* inning
* strength of the current batter
* strength of the next batter
* which relievers have already been used

## Reward Function

The main objective is pretty simple: **allow as few runs as possible.**

The agent receives a reward of `-1` for every run allowed. I also added penalties to discourage behavior that would not make sense under normal baseball rules, particularly changing pitchers too early and attempting to reuse a pitcher who had already been removed from the game.

## Models

I compared two function approximators within the DQN framework:

1. **Linear neural network**
2. **Convolutional neural network (CNN)**

The linear model ended up performing better. This also makes intuitive sense in hindsight because the state is a relatively small collection of tabular game-state features without the spatial structure that CNNs are generally designed to take advantage of.

The linear model was also useful because I could inspect its learned weights and get a better idea of **why the agent preferred certain pitching decisions in different situations.**

## Results

The linear DQN generally produced better evaluation rewards and allowed fewer runs than the CNN while also being much less computationally expensive.

One of my favorite parts of the project was looking at the weights learned by the linear model. The agent picked up on several relationships that made sense from a baseball perspective.

For example, the model placed a lot of importance on:

* how late the game was
* the strength of the current hitter
* the strength of the hitter on deck
* where runners were on base

The learned weights also differed between relievers, allowing me to look at which pitchers the agent preferred in certain situations.

Because the simulation is stochastic and this version only represents one specific matchup, I would treat these results as a proof of concept rather than an optimal MLB pitching strategy.

## Future Improvements

There are a lot of directions I would like to take this project further, including:

* using a statistic for the reward function that is less variable as runs allowed
* incorporating pitcher/batter handedness and platoon splits
* improving and validating the plate appearance simulation
* training across many different teams and lineups
* making the environment more representative of a full MLB season
* exploring offline reinforcement learning using historical game decisions instead of relying entirely on simulation

## Code Attribution

Parts of the reinforcement learning framework used in this project were based on course materials provided by my professor at William & Mary, which were adapted from Stanford's CS234: Reinforcement Learning course.

I implemented and modified substantial portions of the code for this project, including the custom baseball environment, baseball-specific state and action spaces, reward structure, data processing, training setup, and analysis.

Stanford CS234 assignments:
https://web.stanford.edu/class/cs234/assignments.html

## Paper

A more detailed explanation of the methodology, results, and limitations can be found in the final paper included in this repository.

