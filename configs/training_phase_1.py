#Early stopping tolerance setting
early_stop = EarlyStopping(8,None,0) #giving the 8 tolarence

# optimizers
optim_adamW = optim.AdamW(final_model.parameters(), lr = 2e-4,betas=(0.9, 0.999),weight_decay=1e-4)
# A scheduler here
scheduler = ReduceLROnPlateau(optim_adamW,
                              mode='min',
                              factor=0.5,
                              patience=3,
                             )

# loss function
loss_fn1 = nn.MSELoss()

# Unfreezing the model
final_model.CNN_freezing()

epoch = 150
