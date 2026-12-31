# optimizers
optim_adamW1 = optim.AdamW(model_phase_2.parameters(), lr = 2e-5,betas=(0.9, 0.999),weight_decay=1e-4)
# A scheduler here
scheduler1 = ReduceLROnPlateau(optim_adamW1,
                              mode='min',
                              factor=0.4,
                              patience=3
                              )



# loss function
loss_fn2 = nn.MSELoss()

epoch1 =150
