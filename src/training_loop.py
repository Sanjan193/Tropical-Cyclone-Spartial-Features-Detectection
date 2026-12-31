# making the feeding a function
def model_feed(epochs,
               train_total_loss_per_batch,
               train_loss_array_per_batch,
               val_total_loss_per_batch,
               val_loss_array_per_batch,
               loader_1,
               model,
               optimizer,
               loss,
               device,
               loader_2,
               scheduler,
               early_stop):
   best_val_loss = None
   for epoch in range(epochs):

        train_total_loss_per_batch = 0
        avg_train_loss =0

        val_total_loss_per_batch = 0
        avg_val_loss = 0

        # training part
        model.train()
        for data_1,label_1 in loader_1:
             optimizer.zero_grad()

             data_1,label_1 = data_1.to(device),label_1.to(device)

             train_output = model(data_1)
             losses = loss(train_output,label_1)
             train_total_loss_per_batch = train_total_loss_per_batch + (losses.item())**(1/2)
             losses.backward()
             optimizer.step()
        # -----------------------------------------------------------------
        # validation part
        model.eval()
        with torch.no_grad():
         for data,label_2 in loader_2:

            data,label_2 = data.to(device),label_2.to(device)

            op = model(data)
            loss_val = loss(op,label_2)
            val_total_loss_per_batch = val_total_loss_per_batch + (loss_val.item())**(1/2)



        avg_train_loss = train_total_loss_per_batch/len(loader_1)

        avg_val_loss = val_total_loss_per_batch/len(loader_2)

        # enabling the scheduler
        scheduler.step(avg_val_loss)

        if epoch % 1 == 0 :
                print(f"\n{'='*85}")
                print(f"Epoch {epoch}")
                print(f"{'Training':<40} {'Validation':<40}")
                print(f"{'-'*85}")

                print(f"{'Training Loss':<15}: {avg_train_loss}    "
                      f"{'Validation Loss':<15}: {avg_val_loss}")

                print(f"{'Current LR':<15}: {optimizer.param_groups[0]['lr']}   ")

                print(f"{'='*85}")
                train_loss_array_per_batch.append(avg_train_loss)
                val_loss_array_per_batch.append(avg_val_loss)

        # saving the best validation loss model
        if best_val_loss == None :
          best_val_loss = avg_val_loss

        elif avg_val_loss<best_val_loss:
          best_val_loss =   avg_val_loss
          torch.save(model.state_dict(),"best_model_path.pth")


        early_stop.early_stopping_check(avg_val_loss)

        if early_stop.stop:
          print("Stopping Training")
          break

