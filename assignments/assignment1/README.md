# Assignment 02 — Lossless Predictive Coding for Multimedia Systems

This folder contains my implementation and report for **Homework 2** of the **Multimedia Systems** course during my **Master’s studies at Isfahan University of Technology**, under the supervision of [Dr. Nader Karimi](https://people.iut.ac.ir/en/nader-karimi).

## Overview

The assignment focuses on **lossless predictive coding and reconstruction** of images. The main goal is to implement prediction and reconstruction methods, verify that the reconstruction is lossless, and evaluate the proposed method in terms of entropy, bit rate, and runtime.

## Tasks

1. **MED Predictor and Reconstructor**
   - Implement `MED_Predictor(Input_Image)`
   - Implement `MED_Reconstructor(Error_Image)`
   - Verify lossless reconstruction using:
     ```text
     My_PSNR(MED_Reconstructor(MED_Predictor(Input_Image)), Input_Image)
