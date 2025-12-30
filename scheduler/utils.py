# scheduler/utils.py

import torch
import matplotlib.pyplot as plt

def save_model(model, optimizer, epoch, accuracy_list, name='model.pth'):
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'accuracy_list': accuracy_list
    }, name)

def load_model(name, model, data_type):
    try:
        checkpoint = torch.load(name+'.pth')
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer = torch.optim.Adam(model.parameters())
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        return model, optimizer, checkpoint['epoch'], checkpoint['accuracy_list']
    except:
        return model, torch.optim.Adam(model.parameters()), 0, []

def plot_accuracies(accuracy_list):
    total_loss = [x[0] for x in accuracy_list]
    plt.plot(total_loss)
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.grid(True)
    plt.savefig('training_loss.png')
    plt.close()
