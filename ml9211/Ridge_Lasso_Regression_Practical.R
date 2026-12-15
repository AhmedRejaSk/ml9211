# ==============================================================================
# Ridge and Lasso Regression Practical in R
# ==============================================================================

# Install packages (run once if not installed)
install.packages(c("ISLR2", "glmnet", "tidyverse"))

# ------------------------------------------------------------------------------
# Part I: Preparation and Data
# ------------------------------------------------------------------------------
library(ISLR2)
library(glmnet)
library(tidyverse)

data(Hitters)
head(Hitters)
dim(Hitters)
names(Hitters)

# Check and remove missing observations
colSums(is.na(Hitters))
Hitters <- na.omit(Hitters)
dim(Hitters)

# Create predictor matrix X and response vector y
x <- model.matrix(Salary ~ ., Hitters)[, -1]
y <- Hitters$Salary
dim(x)
head(x)

# ------------------------------------------------------------------------------
# Part II: Ordinary Least Squares (OLS)
# ------------------------------------------------------------------------------
lm_model <- lm(Salary ~ ., data = Hitters)
summary(lm_model)

# ------------------------------------------------------------------------------
# Part III: Ridge Regression (alpha = 0)
# ------------------------------------------------------------------------------
# Step 1: Fit Ridge over a sequence of lambda values
ridge_model <- glmnet(x, y, alpha = 0)

# Step 2: Plot coefficient paths
plot(ridge_model, xvar = "lambda", label = TRUE)

# Step 3: 10-fold cross-validation
set.seed(123)
cv_ridge <- cv.glmnet(x, y, alpha = 0, nfolds = 10)
plot(cv_ridge)

# Step 4: Find the two important lambda values
cv_ridge$lambda.min
cv_ridge$lambda.1se

# Step 5: Coefficients and prediction
coef(cv_ridge, s = "lambda.min")
ridge_pred <- predict(cv_ridge, newx = x, s = "lambda.min")
ridge_rmse <- sqrt(mean((y - ridge_pred)^2))
ridge_rmse

# ------------------------------------------------------------------------------
# Part IV: Lasso Regression (alpha = 1)
# ------------------------------------------------------------------------------
lasso_model <- glmnet(x, y, alpha = 1)
plot(lasso_model, xvar = "lambda", label = TRUE)

# Cross-validation
set.seed(123)
cv_lasso <- cv.glmnet(x, y, alpha = 1, nfolds = 10)
plot(cv_lasso)

cv_lasso$lambda.min
cv_lasso$lambda.1se

# Coefficients and selected variables
lasso_coef <- coef(cv_lasso, s = "lambda.min")
lasso_coef

lasso_matrix <- as.matrix(lasso_coef)
selected_variables <- rownames(lasso_matrix)[lasso_matrix[, 1] != 0]
selected_variables

# Prediction and RMSE
lasso_pred <- predict(cv_lasso, newx = x, s = "lambda.min")
lasso_rmse <- sqrt(mean((y - lasso_pred)^2))
lasso_rmse

# ------------------------------------------------------------------------------
# Part V: Ridge vs. Lasso (Full-Data Training RMSE Comparison)
# ------------------------------------------------------------------------------
comparison <- data.frame(
  Model = c("OLS", "Ridge", "Lasso"),
  RMSE  = c(
    sqrt(mean(residuals(lm_model)^2)),
    ridge_rmse,
    lasso_rmse
  )
)
print(comparison)

# ------------------------------------------------------------------------------
# Part VI: Train / Test Split (70% Train, 30% Test)
# ------------------------------------------------------------------------------
set.seed(123)
train_index <- sample(1:nrow(x), size = 0.70 * nrow(x))

x_train <- x[train_index, ]
y_train <- y[train_index]

x_test  <- x[-train_index, ]
y_test  <- y[-train_index]

# Ridge on training data
set.seed(123)
ridge_cv <- cv.glmnet(x_train, y_train, alpha = 0, nfolds = 10)
ridge_test_pred <- predict(ridge_cv, newx = x_test, s = "lambda.min")
ridge_test_rmse <- sqrt(mean((y_test - ridge_test_pred)^2))
ridge_test_rmse

# Lasso on training data
set.seed(123)
lasso_cv <- cv.glmnet(x_train, y_train, alpha = 1, nfolds = 10)
lasso_test_pred <- predict(lasso_cv, newx = x_test, s = "lambda.min")
lasso_test_rmse <- sqrt(mean((y_test - lasso_test_pred)^2))
lasso_test_rmse

# ------------------------------------------------------------------------------
# Part VII: Final Test Comparison
# ------------------------------------------------------------------------------
results <- data.frame(
  Model     = c("Ridge", "Lasso"),
  Lambda    = c(ridge_cv$lambda.min, lasso_cv$lambda.min),
  Test_RMSE = c(ridge_test_rmse, lasso_test_rmse)
)
print(results)

# ------------------------------------------------------------------------------
# Part VIII: Coefficient Comparison
# ------------------------------------------------------------------------------
ridge_coef <- as.matrix(coef(ridge_cv, s = "lambda.min"))
lasso_coef <- as.matrix(coef(lasso_cv, s = "lambda.min"))

coef_comparison <- data.frame(
  Variable = rownames(ridge_coef),
  Ridge    = as.numeric(ridge_coef),
  Lasso    = as.numeric(lasso_coef)
)
print(coef_comparison)

