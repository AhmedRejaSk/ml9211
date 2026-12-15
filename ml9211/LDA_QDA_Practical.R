# Practical Assignment -  Linear and Quadratic Discriminant Analysis
# Name: Ahmed Reja Sk | Roll No: DAS252016

library(MASS)
library(ggplot2)
library(caret)

# 1Generate 100 observations for each group and combine
set.seed(123)

mu_A <- c(3, 4)
sigma_A <- matrix(c(4, 1,1, 3), nrow = 2, byrow = TRUE)

mu_B <- c(7, 8)
sigma_B <- matrix(c(5, 2,
                    2, 4), nrow = 2, byrow = TRUE)

group_A <- mvrnorm(n = 100, mu = mu_A, Sigma = sigma_A)
group_B <- mvrnorm(n = 100, mu = mu_B, Sigm a = sigma_B)

data_sim <- rbind(
  data.frame(X1 = group_A[, 1], X2 = group_A[, 2], Group = "Group A"),
  data.frame(X1 = group_B[, 1], X2 = group_B[, 2], Group = "Group B")
)
data_sim$Group <- as.factor(data_sim$Group)
data_sim

#2. First few observations, summary statistics, and scatter plot
head(data_sim)
summary(data_sim)
by(data_sim[, 1:2], data_sim$Group, summary)

ggplot(data_sim, aes(x = X1, y = X2, color = Group)) +
  geom_point(size = 2.5) +
  labs(title = "Scatter Plot of Simulated Data", x = "X1", y = "X2") +
  theme_minimal()

# 3. Train-test split (80% training, 20% testing)
set.seed(123)
idx <- sample(1:nrow(data_sim), size = 0.8 * nrow(data_sim))
train_data <- data_sim[idx, ]
test_data  <- data_sim[-idx, ]

#4. Fit LDA model on training data
lda_model <- lda(Group ~ X1 + X2, data = train_data)
lda_model

lda_model$prior    
lda_model$means   
lda_model$scaling  

# 5. Fit QDA model on training data
qda_model <- qda(Group ~ X1 + X2, data = train_data)
qda_model

# 6. Predict group membership on test set
lda_pred <- predict(lda_model, test_data)$class
qda_pred <- predict(qda_model, test_data)$class

# 7. Confusion matrices and Accuracy, Precision, Recall
cm_lda <- confusionMatrix(lda_pred, test_data$Group, positive = "Group A")
cm_qda <- confusionMatrix(qda_pred, test_data$Group, positive = "Group A")

cm_lda$table
cm_qda$table

# LDA metrics
lda_acc  <- cm_lda$overall["Accuracy"]
lda_prec <- cm_lda$byClass["Precision"]
lda_rec  <- cm_lda$byClass["Recall"]

# QDA metrics
qda_acc  <- cm_qda$overall["Accuracy"]
qda_prec <- cm_qda$byClass["Precision"]
qda_rec  <- cm_qda$byClass["Recall"]

results <- data.frame(
  Model     = c("LDA", "QDA"),
  Accuracy  = c(lda_acc, qda_acc),
  Precision = c(lda_prec, qda_prec),
  Recall    = c(lda_rec, qda_rec)
)
print(results)

# 8. Plot and compare LDA vs QDA decision boundaries
x1_range <- seq(min(data_sim$X1) - 1, max(data_sim$X1) + 1, length.out = 150)
x2_range <- seq(min(data_sim$X2) - 1, max(data_sim$X2) + 1, length.out = 150)
grid <- expand.grid(X1 = x1_range, X2 = x2_range)

grid$lda_prob <- predict(lda_model, grid)$posterior[, "Group B"]
grid$qda_prob <- predict(qda_model, grid)$posterior[, "Group B"]

ggplot(data_sim, aes(x = X1, y = X2, color = Group)) +
  geom_point(size = 2) +
  geom_contour(data = grid, aes(x = X1, y = X2, z = lda_prob),
               breaks = 0.5, color = "black", linetype = "dashed", linewidth = 1) +
  geom_contour(data = grid, aes(x = X1, y = X2, z = qda_prob),
               breaks = 0.5, color = "darkgreen", linewidth = 1) +
  labs(title = "LDA (Dashed Black) vs QDA (Solid Green) Decision Boundaries",
       x = "X1", y = "X2") +
  theme_minimal()

# 9. Comparison & Reason for Differences:
# Group A and Group B have different covariance matrices (Sigma_A != Sigma_B).
# LDA assumes equal covariance matrices and draws a straight line boundary,
# whereas QDA estimates separate covariance matrices for each group and produces
# a curved (quadratic) boundary, often giving slightly better accuracy when group
# spreads differ.

# 10. Predict new observation X1 = 5, X2 = 6 (Simulated models vs Theoretical method)
new_obs <- data.frame(X1 = 5, X2 = 6)

# Using fitted models on simulated data
predict(lda_model, new_obs)
predict(qda_model, new_obs)

# Using theoretical bivariate normal densities (equal priors = 0.5)
x0 <- c(5, 6)
d_A <- mahalanobis(x0, mu_A, sigma_A)
d_B <- mahalanobis(x0, mu_B, sigma_B)

f_A <- (1 / (2 * pi * sqrt(det(sigma_A)))) * exp(-0.5 * d_A)
f_B <- (1 / (2 * pi * sqrt(det(sigma_B)))) * exp(-0.5 * d_B)

prob_A <- f_A / (f_A + f_B)
prob_B <- f_B / (f_A + f_B)

theo_result <- data.frame(
  Prob_Group_A = prob_A,
  Prob_Group_B = prob_B,
  Predicted_Group = ifelse(prob_A > prob_B, "Group A", "Group B")
)
print(theo_result)
