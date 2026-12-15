# PRACTICAL 1 — XGBOOST REGRESSION (COMPACT MERGED SCRIPT)
library(ISLR2); library(xgboost)
data(Hitters); Hitters <- na.omit(Hitters)
X <- model.matrix(Salary ~ ., Hitters)[, -1]; y <- Hitters$Salary

set.seed(123)
id1 <- sample(seq_len(nrow(X)), floor(0.70 * nrow(X)))
rest <- setdiff(seq_len(nrow(X)), id1)
id2 <- sample(rest, floor(0.50 * length(rest)))
id3 <- setdiff(rest, id2)
dtr <- xgb.DMatrix(X[id1, , drop = FALSE], label = y[id1])
dva <- xgb.DMatrix(X[id2, , drop = FALSE], label = y[id2])
dte <- xgb.DMatrix(X[id3, , drop = FALSE], label = y[id3])

#fit the model 

parms <- list(objective = "reg:squarederror", eval_metric = "rmse", eta = 0.05,
              max_depth = 3, min_child_weight = 1, subsample = 0.8,
              colsample_bytree = 0.8, lambda = 1, alpha = 0)
set.seed(123)
fit <- xgb.train(params = parms, data = dtr, nrounds = 1000,
                 evals = list(train = dtr, validation = dva),
                 early_stopping_rounds = 30, verbose = 0,
                 callbacks = list(xgb.cb.evaluation.log(),
                                  xgb.cb.early.stop(stopping_rounds = 30)))

elog <- attributes(fit)$evaluation_log
plot(elog$iter, elog$validation_rmse, type = "l", xlab = "Iteration", ylab = "Validation RMSE")
pv <- predict(fit, dva); cat("Validation RMSE:", sqrt(mean((y[id2] - pv)^2)), "\n")
imp <- xgb.importance(feature_names = colnames(X), model = fit)
print(imp); xgb.plot.importance(imp, top_n = 15)
pt <- predict(fit, dte)
print(c(RMSE = sqrt(mean((y[id3] - pt)^2)), MAE = mean(abs(y[id3] - pt))))

#hyperparameter & final evaluation & 

grid <- expand.grid(depth = c(2, 3, 5), eta = c(0.03, 0.10))
out <- data.frame()
for (i in seq_len(nrow(grid))) {
  p <- parms; p$max_depth <- grid$depth[i]; p$eta <- grid$eta[i]
  set.seed(100 + i)
  f <- xgb.train(params = p, data = dtr, nrounds = 800, evals = list(validation = dva),
                 early_stopping_rounds = 25, verbose = 0,
                 callbacks = list(xgb.cb.evaluation.log(), xgb.cb.early.stop(stopping_rounds = 25)))
  z <- predict(f, dva)
  out <- rbind(out, data.frame(depth = p$max_depth, eta = p$eta,
                               best_iteration = as.numeric(xgb.attributes(f)$best_iteration),
                               validation_RMSE = sqrt(mean((y[id2] - z)^2))))
}
print(out[order(out$validation_RMSE), ])




# PRACTICAL 2 — MEAN SHIFT CLUSTERING (COMPACT MERGED SCRIPT)




set.seed(42); n <- 100
dat <- rbind(cbind(rnorm(n, -2, .45), rnorm(n, -1, .5)),
             cbind(rnorm(n, 2, .5), rnorm(n, 1, .45)),
             cbind(rnorm(n, 0, .5), rnorm(n, 3, .45)))
dat <- as.data.frame(dat); names(dat) <- c("x1", "x2")
plot(dat$x1, dat$x2, pch = 19, main = "Synthetic 2D Data")

ms_point <- function(start, data, h, tol = 1e-4, max_iter = 100) {
  m <- as.numeric(start)
  for (it in seq_len(max_iter)) {
    d2 <- rowSums(sweep(data, 2, m, "-")^2)
    w  <- exp(-d2 / (2 * h^2))
    m2 <- colSums(data * w) / sum(w)
    if (sqrt(sum((m2 - m)^2)) < tol) { m <- m2; break }
    m <- m2
  }
  list(mode = m, iterations = it)
}

mean_shift <- function(data, h) {
  data <- as.matrix(data)
  modes <- matrix(NA_real_, nrow(data), ncol(data))
  its <- integer(nrow(data))
  for (i in seq_len(nrow(data))) {
    r <- ms_point(data[i, ], data, h)
    modes[i, ] <- r$mode; its[i] <- r$iterations
  }
  list(modes = modes, iterations = its)
}

Z <- as.matrix(dat); h <- .8
ms <- mean_shift(Z, h)
print(summary(ms$iterations))

hc <- hclust(dist(ms$modes), method = "complete")
cl <- cutree(hc, h = h / 2)
print(table(cl))

plot(dat$x1, dat$x2, col = cl, pch = 19, main = paste("Mean Shift, bandwidth", h))
centres <- aggregate(ms$modes, by = list(cluster = cl), FUN = mean)
points(centres[, 2], centres[, 3], pch = 8, cex = 2, lwd = 2)

hs <- c(.35, .6, .8, 1.2, 1.8)
counts <- integer(length(hs))
for (j in seq_along(hs)) {
  s <- mean_shift(Z, hs[j])
  hx <- hclust(dist(s$modes), method = "complete")
  lab <- cutree(hx, h = hs[j] / 2)
  counts[j] <- length(unique(lab))
}
print(data.frame(bandwidth = hs, clusters = counts))

set.seed(42); km <- kmeans(Z, centers = 3, nstart = 25)
par(mfrow = c(1, 2))
plot(dat$x1, dat$x2, col = cl, pch = 19, main = "Mean Shift")
plot(dat$x1, dat$x2, col = km$cluster, pch = 19, main = "K-means")
par(mfrow = c(1, 1))


# PRACTICAL 3 — ARTIFICIAL NEURAL NETWORK REGRESSION (COMPACT MERGED SCRIPT)
# install.packages("nnet") # Uncomment if nnet is not installed yet



library(ISLR2); library(nnet)
data(Hitters); Hitters <- na.omit(Hitters)
X <- model.matrix(Salary ~ ., Hitters)[, -1]; y <- Hitters$Salary

set.seed(123)
tr <- sample(seq_len(nrow(X)), floor(0.70 * nrow(X)))
te <- setdiff(seq_len(nrow(X)), tr)
xtr <- X[tr, , drop = FALSE]; xte <- X[te, , drop = FALSE]
ytr <- y[tr]; yte <- y[te]

# Scale predictors and target using training-set statistics only
mu <- colMeans(xtr); sig <- apply(xtr, 2, sd); sig[sig == 0] <- 1
xtr_s <- scale(xtr, center = mu, scale = sig)
xte_s <- scale(xte, center = mu, scale = sig)
ym <- mean(ytr); ys <- sd(ytr); ytr_s <- (ytr - ym) / ys

set.seed(123)
ann <- nnet(x = xtr_s, y = ytr_s, size = 5, linout = TRUE, decay = 0.01, maxit = 1000, trace = FALSE)
p <- as.numeric(predict(ann, xte_s)) * ys + ym
print(c(RMSE = sqrt(mean((yte - p)^2)), MAE = mean(abs(yte - p))))
plot(yte, p, xlab = "Observed", ylab = "Predicted", main = "ANN: Observed vs Predicted")
abline(0, 1, lty = 2, col = "red")

# Tune hidden-layer size and weight decay using a 20% validation split
set.seed(456)
va <- sample(seq_len(nrow(xtr_s)), floor(0.20 * nrow(xtr_s)))
sub <- setdiff(seq_len(nrow(xtr_s)), va)
grid <- expand.grid(size = c(2, 5, 8), decay = c(0.001, 0.01, 0.1))
tune <- data.frame()

for (i in seq_len(nrow(grid))) {
  set.seed(100 + i)
  f <- nnet(xtr_s[sub, , drop = FALSE], ytr_s[sub], size = grid$size[i],
            linout = TRUE, decay = grid$decay[i], maxit = 1000, trace = FALSE)
  q <- as.numeric(predict(f, xtr_s[va, , drop = FALSE])) * ys + ym
  tune <- rbind(tune, data.frame(size = grid$size[i], decay = grid$decay[i],
                                 validation_RMSE = sqrt(mean((ytr[va] - q)^2))))
}
print(tune[order(tune$validation_RMSE), ])

# Refit best ANN on full training set and compare against OLS on test set
best <- tune[which.min(tune$validation_RMSE), ]
set.seed(789)
ann2 <- nnet(x = xtr_s, y = ytr_s, size = best$size, linout = TRUE,
             decay = best$decay, maxit = 1500, trace = FALSE)
p2 <- as.numeric(predict(ann2, xte_s)) * ys + ym

lmdata <- data.frame(Salary = ytr, xtr)
ols <- lm(Salary ~ ., data = lmdata)
ols_p <- predict(ols, newdata = data.frame(xte))

print(data.frame(Model = c("OLS", "ANN"),
                 RMSE = c(sqrt(mean((yte - ols_p)^2)), sqrt(mean((yte - p2)^2))),
                 MAE  = c(mean(abs(yte - ols_p)), mean(abs(yte - p2)))))


