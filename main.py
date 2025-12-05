# deeper cnn model for mnist - Hyperparameter Investigation
from numpy import mean
from numpy import std
from matplotlib import pyplot
from sklearn.model_selection import KFold
from keras.datasets import mnist
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Conv2D
from keras.layers import MaxPooling2D
from keras.layers import Dense
from keras.layers import Flatten
from keras.optimizers import SGD
import json
import os

# load train and test dataset
def load_dataset():
	# load dataset
	(trainX, trainY), (testX, testY) = mnist.load_data()
	# reshape dataset to have a single channel
	trainX = trainX.reshape((trainX.shape[0], 28, 28, 1))
	testX = testX.reshape((testX.shape[0], 28, 28, 1))
	# one hot encode target values
	trainY = to_categorical(trainY)
	testY = to_categorical(testY)
	return trainX, trainY, testX, testY

# scale pixels
def prep_pixels(train, test):
	# convert from integers to floats
	train_norm = train.astype('float32')
	test_norm = test.astype('float32')
	# normalize to range 0-1
	train_norm = train_norm / 255.0
	test_norm = test_norm / 255.0
	# return normalized images
	return train_norm, test_norm

# ============================================
# MODEL DEFINITIONS - Different Architectures
# ============================================

# Model 1: Simple Model (fewer layers and neurons)
def define_model_simple(learning_rate=0.01):
	model = Sequential()
	model.add(Conv2D(16, (3, 3), activation='relu', kernel_initializer='he_uniform', input_shape=(28, 28, 1)))
	model.add(MaxPooling2D((2, 2)))
	model.add(Flatten())
	model.add(Dense(50, activation='relu', kernel_initializer='he_uniform'))
	model.add(Dense(10, activation='softmax'))
	# compile model
	opt = SGD(learning_rate=learning_rate, momentum=0.9)
	model.compile(optimizer=opt, loss='categorical_crossentropy', metrics=['accuracy'])
	return model

# Model 2: Baseline Model (original)
def define_model_baseline(learning_rate=0.01):
	model = Sequential()
	model.add(Conv2D(32, (3, 3), activation='relu', kernel_initializer='he_uniform', input_shape=(28, 28, 1)))
	model.add(MaxPooling2D((2, 2)))
	model.add(Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_uniform'))
	model.add(Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_uniform'))
	model.add(MaxPooling2D((2, 2)))
	model.add(Flatten())
	model.add(Dense(100, activation='relu', kernel_initializer='he_uniform'))
	model.add(Dense(10, activation='softmax'))
	# compile model
	opt = SGD(learning_rate=learning_rate, momentum=0.9)
	model.compile(optimizer=opt, loss='categorical_crossentropy', metrics=['accuracy'])
	return model

# Model 3: Complex Model (more layers and neurons)
def define_model_complex(learning_rate=0.01):
	model = Sequential()
	model.add(Conv2D(32, (3, 3), activation='relu', kernel_initializer='he_uniform', input_shape=(28, 28, 1)))
	model.add(Conv2D(32, (3, 3), activation='relu', kernel_initializer='he_uniform'))
	model.add(MaxPooling2D((2, 2)))
	model.add(Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_uniform'))
	model.add(Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_uniform'))
	model.add(MaxPooling2D((2, 2)))
	model.add(Conv2D(128, (3, 3), activation='relu', kernel_initializer='he_uniform'))
	model.add(Flatten())
	model.add(Dense(200, activation='relu', kernel_initializer='he_uniform'))
	model.add(Dense(100, activation='relu', kernel_initializer='he_uniform'))
	model.add(Dense(10, activation='softmax'))
	# compile model
	opt = SGD(learning_rate=learning_rate, momentum=0.9)
	model.compile(optimizer=opt, loss='categorical_crossentropy', metrics=['accuracy'])
	return model

# Model 4: Very Complex Model (many layers - may cause overfitting)
def define_model_very_complex(learning_rate=0.01):
	model = Sequential()
	model.add(Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_uniform', input_shape=(28, 28, 1)))
	model.add(Conv2D(64, (3, 3), activation='relu', kernel_initializer='he_uniform'))
	model.add(MaxPooling2D((2, 2)))
	model.add(Conv2D(128, (3, 3), activation='relu', kernel_initializer='he_uniform'))
	model.add(Conv2D(128, (3, 3), activation='relu', kernel_initializer='he_uniform'))
	model.add(MaxPooling2D((2, 2)))
	model.add(Conv2D(256, (3, 3), activation='relu', kernel_initializer='he_uniform'))
	model.add(Flatten())
	model.add(Dense(512, activation='relu', kernel_initializer='he_uniform'))
	model.add(Dense(256, activation='relu', kernel_initializer='he_uniform'))
	model.add(Dense(128, activation='relu', kernel_initializer='he_uniform'))
	model.add(Dense(10, activation='softmax'))
	# compile model
	opt = SGD(learning_rate=learning_rate, momentum=0.9)
	model.compile(optimizer=opt, loss='categorical_crossentropy', metrics=['accuracy'])
	return model

# ============================================
# EVALUATION FUNCTIONS
# ============================================

# evaluate a model using k-fold cross-validation
def evaluate_model(dataX, dataY, model_func, learning_rate=0.01, epochs=10, n_folds=5, model_name="Model"):
	scores, histories = list(), list()
	train_accs, val_accs = list(), list()
	
	print(f"\n{'='*60}")
	print(f"Evaluating: {model_name}")
	print(f"Learning Rate: {learning_rate}, Epochs: {epochs}")
	print(f"{'='*60}")
	
	# prepare cross validation
	kfold = KFold(n_folds, shuffle=True, random_state=1)
	# enumerate splits
	for fold, (train_ix, test_ix) in enumerate(kfold.split(dataX), 1):
		# define model
		model = model_func(learning_rate)
		# select rows for train and test
		trainX, trainY, testX, testY = dataX[train_ix], dataY[train_ix], dataX[test_ix], dataY[test_ix]
		# fit model
		history = model.fit(trainX, trainY, epochs=epochs, batch_size=32, validation_data=(testX, testY), verbose=0)
		# evaluate model
		_, acc = model.evaluate(testX, testY, verbose=0)
		print(f'Fold {fold}/5: Accuracy = {acc * 100.0:.3f}%')
		
		# Get final train and validation accuracies for overfitting detection
		final_train_acc = history.history['accuracy'][-1]
		final_val_acc = history.history['val_accuracy'][-1]
		train_accs.append(final_train_acc)
		val_accs.append(final_val_acc)
		
		# stores scores
		scores.append(acc)
		histories.append(history)
	
	# Calculate overfitting metric (difference between train and validation accuracy)
	avg_train_acc = mean(train_accs)
	avg_val_acc = mean(val_accs)
	overfitting_gap = avg_train_acc - avg_val_acc
	
	print(f"\nResults Summary:")
	print(f"  Mean Accuracy: {mean(scores)*100:.3f}% (std: {std(scores)*100:.3f}%)")
	print(f"  Train Accuracy: {avg_train_acc*100:.3f}%")
	print(f"  Validation Accuracy: {avg_val_acc*100:.3f}%")
	print(f"  Overfitting Gap: {overfitting_gap*100:.3f}%")
	if overfitting_gap > 0.05:  # 5% difference indicates overfitting
		print(f"  ⚠️  WARNING: Potential overfitting detected!")
	
	return scores, histories, {
		'mean_accuracy': float(mean(scores)),
		'std_accuracy': float(std(scores)),
		'train_accuracy': float(avg_train_acc),
		'val_accuracy': float(avg_val_acc),
		'overfitting_gap': float(overfitting_gap),
		'model_name': model_name,
		'learning_rate': learning_rate,
		'epochs': epochs
	}

# ============================================
# PLOTTING FUNCTIONS
# ============================================

# plot diagnostic learning curves
def summarize_diagnostics(histories, model_name="Model", save_path=None):
	fig, axes = pyplot.subplots(2, 1, figsize=(10, 8))
	fig.suptitle(f'Learning Curves: {model_name}', fontsize=14)
	
	# plot loss
	axes[0].set_title('Cross Entropy Loss')
	for i, history in enumerate(histories):
		axes[0].plot(history.history['loss'], color='blue', alpha=0.3, label='train' if i == 0 else '')
		axes[0].plot(history.history['val_loss'], color='orange', alpha=0.3, label='validation' if i == 0 else '')
	axes[0].set_xlabel('Epoch')
	axes[0].set_ylabel('Loss')
	axes[0].legend()
	axes[0].grid(True)
	
	# plot accuracy
	axes[1].set_title('Classification Accuracy')
	for i, history in enumerate(histories):
		axes[1].plot(history.history['accuracy'], color='blue', alpha=0.3, label='train' if i == 0 else '')
		axes[1].plot(history.history['val_accuracy'], color='orange', alpha=0.3, label='validation' if i == 0 else '')
	axes[1].set_xlabel('Epoch')
	axes[1].set_ylabel('Accuracy')
	axes[1].legend()
	axes[1].grid(True)
	
	pyplot.tight_layout()
	if save_path:
		pyplot.savefig(save_path)
		print(f"  Saved plot to: {save_path}")
	else:
		pyplot.show()
	pyplot.close()

# summarize model performance
def summarize_performance(scores, model_name="Model", save_path=None):
	print(f'\nPerformance Summary: {model_name}')
	print(f'Accuracy: mean={mean(scores)*100:.3f}% std={std(scores)*100:.3f}%, n={len(scores)}')
	
	pyplot.figure(figsize=(8, 6))
	pyplot.boxplot(scores)
	pyplot.title(f'Accuracy Distribution: {model_name}')
	pyplot.ylabel('Accuracy')
	pyplot.grid(True)
	
	if save_path:
		pyplot.savefig(save_path)
		print(f"  Saved plot to: {save_path}")
	else:
		pyplot.show()
	pyplot.close()

# ============================================
# COMPARISON AND REPORTING
# ============================================

def compare_all_results(all_results):
	"""Compare all experiment results and create summary"""
	print("\n" + "="*80)
	print("COMPREHENSIVE RESULTS COMPARISON")
	print("="*80)
	
	# Sort by mean accuracy
	sorted_results = sorted(all_results, key=lambda x: x['mean_accuracy'], reverse=True)
	
	print(f"\n{'Model Name':<30} {'LR':<8} {'Epochs':<8} {'Mean Acc':<12} {'Val Acc':<12} {'Overfit Gap':<12}")
	print("-"*80)
	
	for result in sorted_results:
		print(f"{result['model_name']:<30} {result['learning_rate']:<8.4f} {result['epochs']:<8} "
		      f"{result['mean_accuracy']*100:>10.3f}% {result['val_accuracy']*100:>10.3f}% "
		      f"{result['overfitting_gap']*100:>10.3f}%")
	
	# Find best model
	best = sorted_results[0]
	print(f"\n🏆 Best Model: {best['model_name']}")
	print(f"   Accuracy: {best['mean_accuracy']*100:.3f}%")
	print(f"   Learning Rate: {best['learning_rate']}")
	print(f"   Epochs: {best['epochs']}")
	
	# Check for overfitting
	print(f"\n📊 Overfitting Analysis:")
	overfitting_models = [r for r in sorted_results if r['overfitting_gap'] > 0.05]
	if overfitting_models:
		print(f"   ⚠️  {len(overfitting_models)} model(s) show signs of overfitting:")
		for model in overfitting_models:
			print(f"      - {model['model_name']}: {model['overfitting_gap']*100:.3f}% gap")
	else:
		print("   ✓ No significant overfitting detected")
	
	return sorted_results

def save_results_to_json(all_results, filename='experiment_results.json'):
	"""Save all results to JSON file"""
	with open(filename, 'w') as f:
		json.dump(all_results, f, indent=2)
	print(f"\n💾 Results saved to: {filename}")

# ============================================
# MAIN EXPERIMENT RUNNER
# ============================================

def run_experiments():
	"""Run all experiments with different configurations"""
	
	# Load and prepare data
	print("Loading MNIST dataset...")
	trainX, trainY, testX, testY = load_dataset()
	trainX, testX = prep_pixels(trainX, testX)
	
	# Combine train and test for k-fold (as in original code)
	allX = trainX
	allY = trainY
	
	all_results = []
	
	# Create results directory
	os.makedirs('results', exist_ok=True)
	os.makedirs('results/plots', exist_ok=True)
	
	# ============================================
	# EXPERIMENT 1: Different Model Architectures (Baseline LR and Epochs)
	# ============================================
	print("\n" + "="*80)
	print("EXPERIMENT 1: Testing Different Model Architectures")
	print("="*80)
	
	models = [
		(define_model_simple, "Simple Model (1 Conv, 1 Dense)"),
		(define_model_baseline, "Baseline Model (3 Conv, 2 Dense)"),
		(define_model_complex, "Complex Model (5 Conv, 3 Dense)"),
		(define_model_very_complex, "Very Complex Model (5 Conv, 4 Dense)")
	]
	
	for model_func, model_name in models:
		scores, histories, result = evaluate_model(
			allX, allY, 
			model_func, 
			learning_rate=0.01, 
			epochs=10,
			model_name=model_name
		)
		all_results.append(result)
		
		# Save plots
		plot_name = model_name.replace(' ', '_').replace('(', '').replace(')', '').replace(',', '')
		summarize_diagnostics(histories, model_name, f'results/plots/{plot_name}_curves.png')
		summarize_performance(scores, model_name, f'results/plots/{plot_name}_boxplot.png')
	
	# ============================================
	# EXPERIMENT 2: Different Learning Rates (Baseline Model)
	# ============================================
	print("\n" + "="*80)
	print("EXPERIMENT 2: Testing Different Learning Rates")
	print("="*80)
	
	learning_rates = [0.001, 0.01, 0.1]
	
	for lr in learning_rates:
		scores, histories, result = evaluate_model(
			allX, allY,
			define_model_baseline,
			learning_rate=lr,
			epochs=10,
			model_name=f"Baseline Model (LR={lr})"
		)
		all_results.append(result)
		
		plot_name = f"Baseline_LR_{lr}"
		summarize_diagnostics(histories, result['model_name'], f'results/plots/{plot_name}_curves.png')
	
	# ============================================
	# EXPERIMENT 3: Different Epoch Numbers (Baseline Model)
	# ============================================
	print("\n" + "="*80)
	print("EXPERIMENT 3: Testing Different Epoch Numbers (Overfitting Check)")
	print("="*80)
	
	epochs_list = [10, 20, 30, 50]
	
	for epochs in epochs_list:
		scores, histories, result = evaluate_model(
			allX, allY,
			define_model_baseline,
			learning_rate=0.01,
			epochs=epochs,
			model_name=f"Baseline Model (Epochs={epochs})"
		)
		all_results.append(result)
		
		plot_name = f"Baseline_Epochs_{epochs}"
		summarize_diagnostics(histories, result['model_name'], f'results/plots/{plot_name}_curves.png')
	
	# ============================================
	# EXPERIMENT 4: Complex Model with Different Epochs (Overfitting Test)
	# ============================================
	print("\n" + "="*80)
	print("EXPERIMENT 4: Complex Model with Different Epochs (Overfitting Test)")
	print("="*80)
	
	for epochs in [10, 20, 30]:
		scores, histories, result = evaluate_model(
			allX, allY,
			define_model_complex,
			learning_rate=0.01,
			epochs=epochs,
			model_name=f"Complex Model (Epochs={epochs})"
		)
		all_results.append(result)
		
		plot_name = f"Complex_Epochs_{epochs}"
		summarize_diagnostics(histories, result['model_name'], f'results/plots/{plot_name}_curves.png')
	
	# ============================================
	# FINAL SUMMARY
	# ============================================
	compare_all_results(all_results)
	save_results_to_json(all_results)
	
	print("\n" + "="*80)
	print("✅ All experiments completed!")
	print("="*80)
	print("\nGenerated files:")
	print("  - experiment_results.json: All numerical results")
	print("  - results/plots/: All diagnostic plots")
	print("\nYou can now use these results to write your report.")

# ============================================
# ORIGINAL FUNCTION (for backward compatibility)
# ============================================

def define_model():
	"""Original model definition for backward compatibility"""
	return define_model_baseline()

def run_test_harness():
	"""Original test harness for backward compatibility"""
	# load dataset
	trainX, trainY, testX, testY = load_dataset()
	# prepare pixel data
	trainX, testX = prep_pixels(trainX, testX)
	# evaluate model
	scores, histories, _ = evaluate_model(trainX, trainY, define_model_baseline, learning_rate=0.01, epochs=10, model_name="Baseline Model")
	# learning curves
	summarize_diagnostics(histories, "Baseline Model")
	# summarize estimated performance
	summarize_performance(scores, "Baseline Model")

# ============================================
# ENTRY POINT
# ============================================

if __name__ == "__main__":
	# Run all experiments
	run_experiments()
	
	# Uncomment below to run only the original baseline test
	# run_test_harness()
