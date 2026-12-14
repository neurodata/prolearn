The rollout GRU no longer reads an empty flag. Its empty input is all zeros, which no context sample's input is, since each holds a one-hot label.
