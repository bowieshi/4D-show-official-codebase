import torch
import OmegaConf
from training.distill.hmr2.datasets import MixedWebDataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


distill_config = OmegaConf.load("/home/boaoshi/vggt/training/config/distill_model_config.yaml")
distill_data_config = OmegaConf.load("/home/boaoshi/vggt/training/config/distill_model_config.yaml")
print("distill_config: ", distill_config)

distill_train_dataset = MixedWebDataset(distill_config, distill_data_config, train=True).shuffle(4000)
distill_train_dataloader = torch.utils.data.DataLoader(
    distill_train_dataset, 12, 
    drop_last=True, num_workers=8,
    prefetch_factor = 2)

distill_val_dataset = MixedWebDataset(distill_config, distill_data_config, train=False).shuffle(4000)
distill_val_dataloader = torch.utils.data.DataLoader(distill_val_dataset, 32, drop_last=True)

distill_teacher_model = torch.jit.load("/home/boaoshi/vggt/training/distill_teacher_model/hmr2_feature.pt").to(device)
distill_teacher_model.eval()
distill_teacher_model = torch.jit.freeze(distill_teacher_model)
distill_teacher_model = torch.jit.optimize_for_inference(distill_teacher_model)

smpl_head_model = torch.jit.load("/home/boaoshi/vggt/training/distill_teacher_model/hmr2_head.pt").to(device)


self.model.eval()
total_loss = 0.0
tmp_cnt = 0
with torch.no_grad():
    for batch in self.distill_val_dataloader:
        input_images = normalize_images(batch["img"]).to("cuda:0")
        batch_vggt = to_vggt_format(batch)
        teacher_output = self.distill_teacher_model(input_images)
        student_output = self.model(batch_vggt)["smpl_token"]
        print("teacher_output: ", teacher_output.shape)
        print("student_output: ", student_output.shape)
        loss = loss_fn(student_output, teacher_output)
        total_loss += loss.item()
        tmp_cnt += 1
    total_loss = total_loss / tmp_cnt
    wandb.log({"val_loss": total_loss}, step=step)
    self.model.train()