###2. Preparing the R environment once time

install.packages(c("keras3", "ggplot2"))
library(keras3)
use_backend("tensorflow")
reticulate::install_python(version = "3.11:latest")
install_keras()
library(ggplot2)

library(reticulate)
virtualenv_list()
use_virtualenv("r-keras", required = TRUE)

library(keras3)
use_backend("tensorflow")
keras_input(shape = c(8))

#test code is here
library(keras3)







###3. Create a dataset with correlated features

set.seed(2026)
n <- 1200
latent_true <- matrix(rnorm(n * 3), nrow = n, ncol = 3)
# Eight observed variables generated from three underlying factors
X <- cbind(
  x1 = 1.0 * latent_true[,1] + 0.20 * rnorm(n),
  x2 = 0.8 * latent_true[,1] + 0.3 * latent_true[,2] + 0.20 * rnorm(n),
  x3 = 1.1 * latent_true[,2] + 0.20 * rnorm(n),
  x4 = 0.7 * latent_true[,2] - 0.2 * latent_true[,3] + 0.20 * rnorm(n),
  x5 = 1.0 * latent_true[,3] + 0.20 * rnorm(n),
  x6 = 0.5 * latent_true[,1] + 0.7 * latent_true[,3] + 0.20 * rnorm(n),
  x7 = 0.6 * latent_true[,1] - 0.4 * latent_true[,2] + 0.20 * rnorm(n),
  x8 = 0.5 * latent_true[,2] + 0.6 * latent_true[,3] + 0.20 * rnorm(n)
)
# Training/test split
id_train <- sample(seq_len(n), size = floor(0.8 * n))
X_train <- X[id_train, , drop = FALSE]
X_test <- X[-id_train, , drop = FALSE]
# Standardise using training data only
mu <- colMeans(X_train)
sig <- apply(X_train, 2, sd)
X_train_sc <- scale(X_train, center = mu, scale = sig)
X_test_sc <- scale(X_test, center = mu, scale = sig)
dim(X_train_sc)
dim(X_test_sc)



###4. Build and train the autoencoder


p <- ncol(X_train_sc)
k <- 2 # bottleneck dimension
inputs <- keras_input(shape = c(p), name = "input")
# Encoder
encoded <- inputs |>
  layer_dense(units = 6, activation = "relu", name = "encoder_hidden") |>
  layer_dense(units = k, activation = "linear", name = "bottleneck")
# Decoder
decoded <- encoded |>
  layer_dense(units = 6, activation = "relu", name = "decoder_hidden") |>
  layer_dense(units = p, activation = "linear", name = "reconstruction")
autoencoder <- keras_model(inputs = inputs, outputs = decoded)
autoencoder |> compile(
  optimizer = optimizer_adam(learning_rate = 0.001),
  loss = "mse",
  metrics = c("mae")
)
summary(autoencoder)
history <- autoencoder |> fit(
  x = X_train_sc,
  y = X_train_sc, # target equals input
  epochs = 100,
  batch_size = 32,
  validation_split = 0.20,
  shuffle = TRUE,
  verbose = 1
)

plot(history)
# The final training and validation losses
tail(history$metrics$loss, 1)
tail(history$metrics$val_loss, 1)


### 5. Evaluate reconstruction
# Reconstruct the observations
train_recon <- predict(autoencoder, X_train_sc)
test_recon <- predict(autoencoder, X_test_sc)
# Row-wise mean squared reconstruction error
row_mse <- function(actual, reconstructed) {
  rowMeans((actual - reconstructed)^2)
}
train_error <- row_mse(X_train_sc, train_recon)
test_error <- row_mse(X_test_sc, test_recon)
mean(train_error)
mean(test_error)
# Distribution of test reconstruction errors
hist(test_error, breaks = 30,
     main = "Test-set reconstruction error",
     xlab = "Mean squared reconstruction error")



### 6. Extract and visualise the latent representation
library(ggplot2)
encoder <- keras_model(inputs = inputs, outputs = encoded)
Z_train <- predict(encoder, X_train_sc)
Z_test <- predict(encoder, X_test_sc)
latent_df <- data.frame(
  code1 = Z_test[, 1],
  code2 = Z_test[, 2]
)
ggplot(latent_df, aes(x = code1, y = code2)) +
  geom_point(alpha = 0.55) +
  labs(title = "Two-dimensional latent representation",
       x = "Latent coordinate 1",
       y = "Latent coordinate 2") +
  theme_minimal()


###7. Compare bottleneck dimensions
fit_autoencoder <- function(k, X_train_sc, X_test_sc,
                            epochs = 80, batch_size = 32) {
  p <- ncol(X_train_sc)
  inp <- keras_input(shape = c(p))
  code <- inp |>
    layer_dense(units = 6, activation = "relu") |>
    layer_dense(units = k, activation = "linear")
  out <- code |>
    layer_dense(units = 6, activation = "relu") |>
    layer_dense(units = p, activation = "linear")
  model <- keras_model(inputs = inp, outputs = out)
  model |> compile(optimizer = optimizer_adam(0.001),
                   loss = "mse")
  model |> fit(X_train_sc, X_train_sc,
               epochs = epochs, batch_size = batch_size,
               validation_split = 0.2, verbose = 0)
  pred <- predict(model, X_test_sc)
  mean(rowMeans((X_test_sc - pred)^2))
}
set.seed(2026)
bottlenecks <- c(1, 2, 4)
comparison <- data.frame(
  bottleneck = bottlenecks,
  test_mse = sapply(bottlenecks, fit_autoencoder,
                    X_train_sc = X_train_sc,
                    X_test_sc = X_test_sc)
)
print(comparison)
ggplot(comparison, aes(x = factor(bottleneck), y = test_mse)) +
  geom_col() +
  labs(x = "Bottleneck dimension", y = "Test reconstruction MSE",
       title = "Effect of bottleneck size") +
  theme_minimal()


### 8. Reconstruction error for anomaly detection

# Add unusual observations by shifting several variables
set.seed(77)
n_anom <- 40
X_anom <- matrix(rnorm(n_anom * ncol(X)), nrow = n_anom)
colnames(X_anom) <- colnames(X)
X_anom[, 1:2] <- X_anom[, 1:2] + 4
X_anom[, 5] <- X_anom[, 5] - 4
# Apply the training-set scaling parameters
X_anom_sc <- scale(X_anom, center = mu, scale = sig)
anom_recon <- predict(autoencoder, X_anom_sc)
anom_error <- row_mse(X_anom_sc, anom_recon)
# Illustrative threshold: 95th percentile of training errors
threshold <- as.numeric(quantile(train_error, 0.95))
ordinary_flag <- test_error > threshold
anomaly_flag <- anom_error > threshold
mean(ordinary_flag) # fraction of ordinary test cases flagged
mean(anomaly_flag) # fraction of generated anomalies flagged
boxplot(train_error, test_error, anom_error,
        names = c("Training", "Test", "Injected anomalies"),
        ylab = "Reconstruction MSE",
        main = "Reconstruction error comparison")
abline(h = threshold, lty = 2)


#### AUTOENCODER PRACTICAL: CORE SCRIPT


# Packages and backend
library(keras3)
library(ggplot2)
use_backend("tensorflow")
set.seed(2026)
n <- 1200
F <- matrix(rnorm(n * 3), n, 3)
X <- cbind(
  x1 = F[,1] + .20*rnorm(n),
  x2 = .8*F[,1] + .3*F[,2] + .20*rnorm(n),
  x3 = 1.1*F[,2] + .20*rnorm(n),
  x4 = .7*F[,2] - .2*F[,3] + .20*rnorm(n),
  x5 = F[,3] + .20*rnorm(n),
  x6 = .5*F[,1] + .7*F[,3] + .20*rnorm(n),
  x7 = .6*F[,1] - .4*F[,2] + .20*rnorm(n),
  x8 = .5*F[,2] + .6*F[,3] + .20*rnorm(n)
)
i <- sample(seq_len(n), floor(.8*n))
A <- X[i,,drop=FALSE]
B <- X[-i,,drop=FALSE]
m <- colMeans(A)
s <- apply(A, 2, sd)
A <- scale(A, center=m, scale=s)
B <- scale(B, center=m, scale=s)
p <- ncol(A)
inp <- keras_input(shape=c(p))
z <- inp |>
  layer_dense(6, activation="relu") |>
  layer_dense(2, activation="linear")
out <- z |>
  layer_dense(6, activation="relu") |>
  layer_dense(p, activation="linear")
ae <- keras_model(inp, out)
ae |> compile(optimizer=optimizer_adam(0.001), loss="mse")
hist <- ae |> fit(A, A, epochs=100, batch_size=32,
                  validation_split=.2, verbose=1)
plot(hist)
recon <- predict(ae, B)
err <- rowMeans((B-recon)^2)
cat("Test reconstruction MSE:", mean(err), "\n")
hist(err, breaks=30, main="Test reconstruction error",
     xlab="Row-wise reconstruction MSE")
enc <- keras_model(inp, z)
Z <- predict(enc, B)
df <- data.frame(z1=Z[,1], z2=Z[,2])
ggplot(df, aes(z1,z2)) + geom_point(alpha=.5) + theme_minimal()