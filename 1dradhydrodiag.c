//This is the script used to find average runtimes of the code as dependent on thread count






#define _USE_MATH_DEFINES
#include <stdio.h>
#include <math.h>
#include <omp.h>
#include <stdlib.h>

#define NX 1000
#define NT 330
#define CFL 0.3
const double c_light = 2.99792458e10;
const double sigma_sb = 5.670374419e-5;
const double gamma_gas = 5.0/3.0;
const double G = 6.67430e-8;
const double pi = 3.14159265358979323846;

double rho[NX], mom[NX], E[NX], Er[NX];
double DX = 1e12 / NX;
double M_point = 5.972e28;
double DT_macro = 1e5;
FILE *fp_env;


double kappa = 1e-2;
double rho_floor = 1e-20;
double eint_floor = 1e2;

double rho_new[NX], mom_new[NX], E_new[NX], Er_new[NX];

void initialize() {
    double rho0 = 1e-10, u0 = 0.0, p0 = 1e5, T0 = 1e4;

    #pragma omp parallel for
    for (int i=0;i<NX;i++){
        double x = (double)(NX - i)/(double)NX;
        rho[i] = rho0 * (1.0 + 10.0*x);
        double u = u0;
        double p = p0 * rho[i];
        double e_internal = p/(gamma_gas-1.0);
        mom[i] = rho[i]*u;
        E[i] = e_internal + 0.5*rho[i]*u*u;
        Er[i] = 4.0*sigma_sb*pow(T0,4)/c_light;
    }
}

void compute_M_enc(double M_enc[]) {
    M_enc[0] = M_point;

    for (int i=1;i<NX;i++){
        double r_i = (i+0.5)*DX;
        M_enc[i] = M_enc[i-1] + 4.0*pi*r_i*r_i * rho[i-1] * DX;
    }
}

void conserved_to_primitive(double rho_loc[], double mom_loc[], double E_loc[],
                            double u_loc[], double p_loc[]) {

    #pragma omp parallel for
    for (int i=0;i<NX;i++){
        double r = rho_loc[i];
        if (r < rho_floor) r = rho_floor;
        double vel = mom_loc[i]/r;
        double e_tot = E_loc[i];
        double e_int = e_tot - 0.5*r*vel*vel;
        if (e_int < eint_floor) e_int = eint_floor;
        double pressure = (gamma_gas - 1.0) * e_int;
        u_loc[i] = vel;
        p_loc[i] = pressure;
    }
}

double compute_DT_hydro() {
    double max_speed = 1e-10;
    double u_loc[NX], p_loc[NX];
    conserved_to_primitive(rho, mom, E, u_loc, p_loc);

    #pragma omp parallel for reduction(max:max_speed)
    for (int i=0;i<NX;i++){
        double cs = sqrt(fabs(gamma_gas * p_loc[i] / rho[i]));
        double vtot = fabs(u_loc[i]) + cs;
        if (vtot > max_speed) max_speed = vtot;
    }
    if (max_speed < 1e-12) return 1e10;
    return CFL * DX / max_speed;
}

void hydro_step_lf(double DT) {
    double u_loc[NX], p_loc[NX];
    conserved_to_primitive(rho, mom, E, u_loc, p_loc);

    double F0[NX], F1[NX], F2[NX];

    #pragma omp parallel for
    for (int i=0;i<NX;i++){
        F0[i] = mom[i];
        F1[i] = mom[i]*u_loc[i] + p_loc[i];
        F2[i] = u_loc[i] * (E[i] + p_loc[i]);
    }

    double M_enc[NX];
    compute_M_enc(M_enc);

    #pragma omp parallel for
    for (int i=0;i<NX;i++){
        int im = (i==0)?0:(i-1);
        int ip = (i==NX-1)?(NX-1):(i+1);

        double U_mass = 0.5*(rho[ip] + rho[im]) - (DT/(2.0*DX))*(F0[ip] - F0[im]);
        double U_mom = 0.5*(mom[ip] + mom[im]) - (DT/(2.0*DX))*(F1[ip] - F1[im]);
        double U_E   = 0.5*(E[ip] + E[im])     - (DT/(2.0*DX))*(F2[ip] - F2[im]);

        double r = (i+0.5)*DX;
        double a_grav = -G * M_enc[i] / (r*r + 1e-16);
        U_mom += DT * rho[i] * a_grav;
        U_E   += DT * (rho[i] * u_loc[i] * a_grav);

        if (U_mass < rho_floor) U_mass = rho_floor;

        rho_new[i] = U_mass;
        mom_new[i] = U_mom;
        E_new[i]   = U_E;
    }

    #pragma omp parallel for
    for (int i=0;i<NX;i++){
        rho[i] = rho_new[i];
        mom[i] = mom_new[i];
        E[i]   = E_new[i];
    }
}

void radiation_step_implicit(double DT) {

    double D_face[NX+1];

    #pragma omp parallel for
    for (int i=0;i<=NX;i++){
        int il = (i==0)?0:(i-1);
        int ir = (i==NX)?(NX-1):i;
        double rho_face = 0.5*(rho[il] + rho[ir]);
        if (rho_face < rho_floor) rho_face = rho_floor;
        D_face[i] = c_light / (3.0 * kappa * rho_face);
    }

    double a[NX], b[NX], c_arr[NX], d[NX];
    double rdx2 = DT / (DX*DX);

    #pragma omp parallel for
    for (int i=0;i<NX;i++){
        double D_ip = D_face[i+1];
        double D_im = D_face[i];
        double A = - rdx2 * D_im;
        double C = - rdx2 * D_ip;
        double B = 1.0 - (A + C);
        a[i] = A;
        b[i] = B;
        c_arr[i] = C;
        d[i] = Er[i];
    }

    a[0] = 0.0;
    c_arr[NX-1] = 0.0;

    double cp[NX], dp[NX];
    cp[0] = c_arr[0] / b[0];
    dp[0] = d[0] / b[0];
    for (int i=1;i<NX;i++){
        double denom = b[i] - a[i]*cp[i-1];
        if (fabs(denom) < 1e-16) denom = 1e-16;
        cp[i] = c_arr[i] / denom;
        dp[i] = (d[i] - a[i]*dp[i-1]) / denom;
    }
    Er_new[NX-1] = dp[NX-1];
    for (int i=NX-2;i>=0;i--){
        Er_new[i] = dp[i] - cp[i]*Er_new[i+1];
    }

    #pragma omp parallel for
    for (int i=0;i<NX;i++) Er[i] = Er_new[i];
}

void update_pressure_from_conserved(double p_out[]) {
    #pragma omp parallel for
    for (int i=0;i<NX;i++){
        double r = rho[i];
        if (r < rho_floor) r = rho_floor;
        double vel = mom[i]/r;
        double e_int = E[i] - 0.5*r*vel*vel;
        if (e_int < eint_floor) e_int = eint_floor;
        p_out[i] = (gamma_gas - 1.0) * e_int;
    }
}

void apply_accretion_boundary(double DT) {

    double M_env = 0.0;

    #pragma omp parallel for reduction(+:M_env)
    for (int i=0; i<NX; i++){
        double r = (i+0.5)*DX;
        M_env += 4.0 * pi * r*r * rho[i] * DX;
    }

    double r_out = (NX-0.5)*DX;
    double t_dyn = sqrt(r_out*r_out*r_out / (G*(M_point + M_env)));
    double Mdot = M_env / t_dyn;
    double dM = Mdot * DT;
    double V = 4.0 * pi * r_out*r_out * DX;
    double d_rho = dM / V;
    double u_ff = -sqrt(2.0 * G * (M_point + M_env) / r_out);

    int i = NX - 1;
    rho[i] += d_rho;
    mom[i] += d_rho * u_ff;
    E[i]   += d_rho * (0.5 * u_ff*u_ff);
}

double compute_envelope_mass() {
    double M_env = 0.0;
    for (int i=0; i<NX; i++){
        double r = (i+0.5)*DX;
        M_env += 4.0 * pi * r*r * rho[i] * DX;
    }
    return M_env;
}


int main(){
    for (int n = 1; n < 17; n++){
        double totelapsed = 0;
        omp_set_num_threads(n);
        for (int k = 0; k < 5; k++){
            double tstart = omp_get_wtime();
            initialize();


            for (int step=0; step<NT; step++){

                double t_sub = 0.0;
                while (t_sub < DT_macro) {
                    double DT_hydro = compute_DT_hydro();
                    if (t_sub + DT_hydro > DT_macro) DT_hydro = DT_macro - t_sub;
                    hydro_step_lf(DT_hydro);
                    t_sub += DT_hydro;
                }

                radiation_step_implicit(DT_macro);
                apply_accretion_boundary(DT_macro);
                
                double M_env_now = compute_envelope_mass();
                double t_now = step * DT_macro; 


                double max_rho = 0.0, max_u = 0.0, max_p = 0.0;
                double p_loc[NX], u_loc[NX];
                conserved_to_primitive(rho, mom, E, u_loc, p_loc);

                #pragma omp parallel for reduction(max:max_rho, max_u, max_p)
                for (int i=0;i<NX;i++){
                    if (rho[i] > max_rho) max_rho = rho[i];
                    if (fabs(u_loc[i]) > max_u) max_u = fabs(u_loc[i]);
                    if (p_loc[i] > max_p) max_p = p_loc[i];
                }

                //printf("Macro %d: max_rho=%g max_u=%g max_p=%g\n",
                //       step, max_rho, max_u, max_p);
            }

            double finelapsed = omp_get_wtime()-tstart;
            printf("Done. Elapsed=%f s\n", finelapsed);
            totelapsed += finelapsed;
        }   
        printf("Avg %d runtime: %f\n", n, totelapsed/5);  
    }
    return 0;
}
