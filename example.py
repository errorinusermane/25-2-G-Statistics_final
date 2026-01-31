# =============================================================================
# HW Problem: Zero-Inflated Poisson (ZIP) Regression
# =============================================================================
"""
## Problem Statement

You are given data on the number of hospital visits (`visits`) for 500 patients 
over a 6-month period. The explanatory variables are:
- `age`: patient age (in years)
- `chronic`: whether the patient has a chronic condition (0 = No, 1 = Yes)

The data exhibits **excess zeros** (many patients have zero visits), which 
suggests that a standard Poisson model may not be appropriate. Instead, we 
will use a **Zero-Inflated Poisson (ZIP) regression model**.

### Zero-Inflated Poisson (ZIP) Model

The ZIP model assumes:
$$
Y_i = Z_i N_i,
$$
where:
- $Z_i \sim \operatorname{Ber}(p_i)$ (Bernoulli: probability of "activation")
- $N_i \sim \operatorname{Pois}(\lambda_i)$ (Poisson: count when activated)
- $Z_i$ and $N_i$ are independent

The two components are linked to covariates via:
$$
p_i = \sigma(\langle X_i, \alpha \rangle) = \sigma(\alpha_0 + \alpha_1 \cdot \text{age}_i + \alpha_2 \cdot \text{chronic}_i),
$$
$$
\lambda_i = \exp(\langle X_i, \beta \rangle) = \exp(\beta_0 + \beta_1 \cdot \text{age}_i + \beta_2 \cdot \text{chronic}_i),
$$
where $\sigma(t) = \frac{1}{1 + e^{-t}}$ is the sigmoid function.

### Probability Mass Function

$$
P(Y_i = 0) = (1 - p_i) + p_i \, e^{-\lambda_i},
$$
$$
P(Y_i = y) = p_i \, e^{-\lambda_i} \frac{\lambda_i^y}{y!}, \quad y = 1, 2, 3, \ldots
$$

### Log-Likelihood

For a single observation $(y_i, X_i)$, the log-likelihood is:

- If $y_i = 0$:
  $$
  \log L_i = \log\left( (1 - p_i) + p_i \, e^{-\lambda_i} \right)
  $$

- If $y_i > 0$:
  $$
  \log L_i = \log(p_i) - \lambda_i + y_i \log(\lambda_i) - \log(y_i!)
  $$

The total negative log-likelihood is:
$$
-\sum_{i=1}^{n} \log L_i
$$

---

## Tasks

### Task 1: Implement the ZIP Model Class

Complete the following custom layer for the ZIP regression model:

```python
class ZIPRegModel(torch.nn.Module):
    def __init__(self, p):
        super().__init__()
        # p: number of parameters including intercept
        # Two sets of parameters: alpha for Bernoulli, beta for Poisson
        self.alphas = torch.nn.Parameter(torch.randn(p, 1))
        self.betas = torch.nn.Parameter(torch.randn(p, 1))
    
    def forward(self, X):
        # Compute p_i and lambda_i
        # p_i = sigmoid(X @ alpha)
        # lambda_i = exp(X @ beta)
        pass  # Fill in
    
    def loss(self, p, lam, y):
        # Compute negative log-likelihood for ZIP model
        # Use torch.where() to handle y=0 and y>0 cases separately
        pass  # Fill in
```

### Task 2: Train the ZIP Model

Using the data provided below:
1. Create a `TensorDataset` and `DataLoader` (batch_size=25, shuffle=True for training)
2. Initialize the `ZIPRegModel` with appropriate number of parameters
3. Use `torch.optim.SGD` with learning rate 0.001
4. Train for 1000 iterations
5. Plot the training loss history
6. Print the learned parameters (alphas and betas)

### Task 3: Model Evaluation

Calculate the following on the **test set**:
1. **Test MSE** (Mean Squared Error): Compare predicted vs actual counts
2. **Test accuracy for zeros**: What proportion of zeros are correctly predicted?
   - Predict $\hat{y}_i = 0$ if $P(Y_i = 0) > 0.5$, otherwise $\hat{y}_i = \lambda_i$ (rounded)

### Task 4: Compare with Standard Poisson Model

Train a standard Poisson regression model (without zero-inflation) using:
```python
class PoissonRegModel(torch.nn.Module):
    def __init__(self, p):
        super().__init__()
        self.betas = torch.nn.Parameter(torch.randn(p, 1))
    
    def forward(self, X):
        lam = torch.exp(X @ self.betas)
        return lam
    
    def loss(self, lam, y):
        ll = y * torch.log(lam) - lam - torch.lgamma(y + 1.0)
        return -torch.sum(ll)
```

Compare the **Test MSE** between ZIP and standard Poisson models. Which performs better?

---

### Data Generation Code (Provided)

Use the following code to generate the data:
"""

"""
시험에서 제공된 코드 스타일: 1번에 대해

from torch . utils . data import Dataset , DataLoader , TensorDataset
print ( X_train . shape , Y_train . shape )
train = TensorDataset (%%% a0 %%% )
train_loader = DataLoader (%%% a1 %%% )

test = TensorDataset (%%% a2 %%% )
test_loader = DataLoader (%%% a3 %%% )
forward = torch . nn . Linear ( %%% a4 %%% , bias = True
)

def loss_ftn ( yhat , y ) : # uhat1 : [n, 1] , uhat2 : [n, 1]
 %%% b %%%


optimizer = torch . optim . SGD ( %%% c %%% )

history =[]
for i in range (10000) :
 LOSS = %%% d %%%
 for xx , yy in train_loader :
 yhat = %%% e %%%
 loss = loss_ftn ( %%% f %%% )
 loss . backward ()
 optimizer . step ()
 optimizer . zero_grad ()
 LOSS = %%% g %%%
 history . append ( %%% h %%% )

forward = torch . nn . Linear ( %%% a4 %%% , bias = True )
class My_Linear ( torch . nn . Module ) :
def __init__ ( self , p ) :
super () . __init__ ()

self . betas = torch . nn . Parameter ( %%% h %%% )
self . bias = torch . nn . Parameter ( %%% i %%% )

def forward ( self , X ) :
    lam = %%% j %%%
    return lam


시험에서 준 코드 스타일: 2번에 대해

from torch . utils . data import Dataset , DataLoader , TensorDataset
train = TensorDataset ( %%% a %%% )
train_loader = DataLoader ( %%% b %%% , batch_size =512)
test = TensorDataset (%%% c %%%)
test_loader = DataLoader (%%% d %%% , batch_size =512)
forward1 = torch . nn . Linear (%%% e %%%)
forward2 = torch . nn . Linear (%%% f %%%)
def loss_ftn ( uhat1 , uhat2 , y ) : # uhat1 : [n, 1] , uhat2 : [n, 1]
 phat = torch . sigmoid ( uhat1 )
 lambdahat = torch . exp ( uhat2 )
 y = y . reshape ([ -1 ,1])
 return - torch . mean (
 torch . log (1 - phat ) * ( y < 0.5) +
 ( y > 0.5) * (
 torch . log ( phat )
 - lambdahat
 + ( y - 1) * uhat2
 - torch . lgamma ( torch . maximum (y , torch . tensor (1) ) )
 )
)
history =[]
for i in range (1000) :
    Loss =0
    for xx , yy in train_loader :
        uhat1 = forward1 (%%% h %%%)
        uhat2 = forward2 (%%% i %%%)
        loss = loss_ftn (%%% j %%%)
        loss . backward ()
        optimizer . step ()
        optimizer . zero_grad ()
    Loss = %%% k %%%

"""